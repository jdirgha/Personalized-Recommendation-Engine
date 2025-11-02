"""
BERT embedder for generating semantic item and user profile embeddings.

Uses HuggingFace Transformers with mean pooling over valid tokens.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.config import BERTConfig
from src.logging_utils import setup_logger

logger = setup_logger(__name__)


class TextDataset(Dataset):
    """
    Dataset for text items.

    Parameters
    ----------
    texts : list
        List of text strings.
    tokenizer : AutoTokenizer
        HuggingFace tokenizer.
    max_length : int
        Maximum sequence length.
    """

    def __init__(self, texts: List[str], tokenizer: AutoTokenizer, max_length: int):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {key: val.squeeze(0) for key, val in encoding.items()}


class BERTEmbedder:
    """
    BERT-based embedder for items and user profiles.

    Parameters
    ----------
    config : BERTConfig
        BERT configuration.
    device : str, optional
        Device for inference ('cpu' or 'cuda').

    Attributes
    ----------
    tokenizer : AutoTokenizer
        HuggingFace tokenizer.
    model : AutoModel
        HuggingFace BERT model.
    """

    def __init__(self, config: BERTConfig, device: Optional[str] = None):
        self.config = config

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Loading BERT model: {config.model_name} on {self.device}")

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = AutoModel.from_pretrained(config.model_name)
        self.model.to(self.device)
        self.model.eval()

        logger.info("Done: BERT model loaded!")

    def mean_pooling(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply mean pooling over valid tokens.

        Parameters
        ----------
        token_embeddings : torch.Tensor
            Token embeddings from BERT, shape (batch_size, seq_len, hidden_dim).
        attention_mask : torch.Tensor
            Attention mask, shape (batch_size, seq_len).

        Returns
        -------
        torch.Tensor
            Pooled embeddings, shape (batch_size, hidden_dim).
        """
        # Expand attention mask to match embedding dimensions
        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        )

        # Sum embeddings over valid tokens
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)

        # Count valid tokens
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)

        # Compute mean
        return sum_embeddings / sum_mask

    def encode_texts(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Encode texts to embeddings.

        Parameters
        ----------
        texts : list
            List of text strings.
        batch_size : int, optional
            Batch size for inference. If None, uses config.batch_size.
        show_progress : bool
            Whether to show progress bar.

        Returns
        -------
        np.ndarray
            Embeddings, shape (n_texts, hidden_dim).
        """
        if batch_size is None:
            batch_size = self.config.batch_size

        logger.info(f"Encoding {len(texts)} texts with batch size {batch_size}...")

        # Create dataset and dataloader
        dataset = TextDataset(texts, self.tokenizer, self.config.max_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        embeddings = []

        with torch.no_grad():
            iterator = tqdm(dataloader, disable=not show_progress, desc="Encoding")
            for batch in iterator:
                # Move to device
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                # Forward pass
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

                # Pool embeddings
                if self.config.pooling == "mean":
                    pooled = self.mean_pooling(outputs.last_hidden_state, attention_mask)
                elif self.config.pooling == "cls":
                    pooled = outputs.last_hidden_state[:, 0, :]
                elif self.config.pooling == "max":
                    pooled = torch.max(outputs.last_hidden_state, dim=1)[0]
                else:
                    raise ValueError(f"Unknown pooling: {self.config.pooling}")

                # Move to CPU and store
                embeddings.append(pooled.cpu().numpy())

        # Concatenate all batches
        embeddings = np.vstack(embeddings)

        logger.info(f"Done: Encoded embeddings shape: {embeddings.shape}")

        return embeddings

    def embed_items(
        self,
        items_df: pd.DataFrame,
        title_col: str = "title",
        desc_col: str = "description",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate embeddings for items.

        Parameters
        ----------
        items_df : pd.DataFrame
            Items with columns: item_id, title, description.
        title_col : str
            Column name for title.
        desc_col : str
            Column name for description.

        Returns
        -------
        item_ids : np.ndarray
            Item IDs.
        embeddings : np.ndarray
            Item embeddings, shape (n_items, hidden_dim).
        """
        logger.info(f"Generating BERT embeddings for {len(items_df)} items...")

        # Combine title and description with [SEP]
        texts = []
        for _, row in items_df.iterrows():
            title = str(row[title_col]) if pd.notna(row[title_col]) else ""
            desc = str(row[desc_col]) if pd.notna(row[desc_col]) else ""
            combined = f"{title} [SEP] {desc}"
            texts.append(combined)

        # Encode
        embeddings = self.encode_texts(texts)

        item_ids = items_df["item_id"].values

        return item_ids, embeddings

    def create_user_profiles(
        self,
        interactions_df: pd.DataFrame,
        item_embeddings: Dict[str, np.ndarray],
        use_recency_decay: bool = False,
        recency_lambda: float = 0.001,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create user profile embeddings as weighted mean of interacted items.

        Parameters
        ----------
        interactions_df : pd.DataFrame
            Interactions with columns: user_id, item_id, rating, timestamp.
        item_embeddings : dict
            Mapping from item_id to embedding vector.
        use_recency_decay : bool
            Whether to apply recency decay to weights.
        recency_lambda : float
            Decay rate for recency (exp(-lambda * days_ago)).

        Returns
        -------
        user_ids : np.ndarray
            User IDs.
        profiles : np.ndarray
            User profile embeddings, shape (n_users, hidden_dim).
        """
        logger.info(f"Creating user profiles for {interactions_df['user_id'].nunique()} users...")

        # Group by user
        user_profiles = {}

        if use_recency_decay:
            # Compute days ago from max timestamp
            max_ts = interactions_df["timestamp"].max()
            interactions_df = interactions_df.copy()
            interactions_df["days_ago"] = (max_ts - interactions_df["timestamp"]) / 86400

        for user_id, group in interactions_df.groupby("user_id"):
            # Get item embeddings for this user's interactions
            item_vecs = []
            weights = []

            for _, row in group.iterrows():
                item_id = row["item_id"]
                if item_id in item_embeddings:
                    item_vecs.append(item_embeddings[item_id])

                    # Compute weight
                    weight = row.get("rating", 1.0)
                    if use_recency_decay:
                        decay = np.exp(-recency_lambda * row["days_ago"])
                        weight *= decay

                    weights.append(weight)

            if len(item_vecs) > 0:
                # Weighted mean
                item_vecs = np.array(item_vecs)
                weights = np.array(weights)
                weights = weights / weights.sum()  # Normalize

                profile = np.average(item_vecs, axis=0, weights=weights)
                user_profiles[user_id] = profile

        # Convert to arrays
        user_ids = np.array(list(user_profiles.keys()))
        profiles = np.array(list(user_profiles.values()))

        logger.info(f"Done: Created {len(user_profiles)} user profiles")

        return user_ids, profiles

    def cosine_similarity(
        self,
        query: np.ndarray,
        candidates: np.ndarray,
    ) -> np.ndarray:
        """
        Compute cosine similarity between query and candidate vectors.

        Parameters
        ----------
        query : np.ndarray
            Query vector, shape (hidden_dim,).
        candidates : np.ndarray
            Candidate vectors, shape (n_candidates, hidden_dim).

        Returns
        -------
        np.ndarray
            Cosine similarities, shape (n_candidates,).
        """
        # Normalize vectors
        query_norm = query / (np.linalg.norm(query) + 1e-9)
        candidates_norm = candidates / (np.linalg.norm(candidates, axis=1, keepdims=True) + 1e-9)

        # Dot product
        similarities = np.dot(candidates_norm, query_norm)

        return similarities

    def get_top_k_similar(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get top-K most similar candidates to query.

        Parameters
        ----------
        query_embedding : np.ndarray
            Query embedding, shape (hidden_dim,).
        candidate_embeddings : np.ndarray
            Candidate embeddings, shape (n_candidates, hidden_dim).
        k : int
            Number of top candidates to return.

        Returns
        -------
        top_indices : np.ndarray
            Indices of top-K candidates.
        top_scores : np.ndarray
            Cosine similarity scores of top-K candidates.
        """
        similarities = self.cosine_similarity(query_embedding, candidate_embeddings)

        # Get top-K
        top_k = min(k, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_scores = similarities[top_indices]

        return top_indices, top_scores

