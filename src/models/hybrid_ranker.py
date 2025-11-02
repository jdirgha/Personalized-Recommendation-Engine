"""
Hybrid ranker combining collaborative filtering (ALS) and content-based (BERT) signals.

Blends normalized scores from both models to produce final rankings.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import HybridConfig
from src.logging_utils import setup_logger

logger = setup_logger(__name__)


class HybridRanker:
    """
    Hybrid recommendation ranker.

    Combines ALS collaborative filtering scores with BERT content similarity scores.

    Parameters
    ----------
    config : HybridConfig
        Hybrid ranking configuration.
    als_trainer : ALSTrainer
        Trained ALS model.
    bert_embedder : BERTEmbedder
        BERT embedder instance.
    item_embeddings : dict
        Mapping from item_id to BERT embedding.
    user_profiles : dict
        Mapping from user_id to user profile embedding.
    user2idx : dict
        Mapping from user_id to user index.
    item2idx : dict
        Mapping from item_id to item index.
    idx2item : dict
        Mapping from item index to item_id.

    Attributes
    ----------
    alpha : float
        Blending weight (alpha * ALS + (1-alpha) * content).
    """

    def __init__(
        self,
        config: HybridConfig,
        als_trainer,
        bert_embedder,
        item_embeddings: Dict[str, np.ndarray],
        user_profiles: Dict[str, np.ndarray],
        user2idx: Dict[str, int],
        item2idx: Dict[str, int],
        idx2item: Dict[int, str],
    ):
        self.config = config
        self.als_trainer = als_trainer
        self.bert_embedder = bert_embedder
        self.item_embeddings = item_embeddings
        self.user_profiles = user_profiles
        self.user2idx = user2idx
        self.item2idx = item2idx
        self.idx2item = idx2item
        self.alpha = config.alpha

        logger.info(f"Initialized HybridRanker with alpha={self.alpha}")

    def normalize_scores(
        self,
        scores: np.ndarray,
        method: str = "minmax",
    ) -> np.ndarray:
        """
        Normalize scores to [0, 1].

        Parameters
        ----------
        scores : np.ndarray
            Raw scores.
        method : str
            Normalization method ('minmax' or 'zscore').

        Returns
        -------
        np.ndarray
            Normalized scores.
        """
        if len(scores) == 0:
            return scores

        if method == "minmax":
            min_val = scores.min()
            max_val = scores.max()
            if max_val - min_val < 1e-9:
                return np.ones_like(scores) * 0.5
            return (scores - min_val) / (max_val - min_val)

        elif method == "zscore":
            mean = scores.mean()
            std = scores.std()
            if std < 1e-9:
                return np.zeros_like(scores)
            normalized = (scores - mean) / std
            # Clip to reasonable range
            normalized = np.clip(normalized, -3, 3)
            # Scale to [0, 1]
            return (normalized + 3) / 6

        else:
            raise ValueError(f"Unknown normalization method: {method}")

    def blend_scores(
        self,
        als_scores: np.ndarray,
        content_scores: np.ndarray,
        alpha: Optional[float] = None,
    ) -> np.ndarray:
        """
        Blend ALS and content scores.

        Parameters
        ----------
        als_scores : np.ndarray
            Normalized ALS scores.
        content_scores : np.ndarray
            Normalized content scores.
        alpha : float, optional
            Blending weight. If None, uses config.alpha.

        Returns
        -------
        np.ndarray
            Blended scores.
        """
        if alpha is None:
            alpha = self.alpha

        return alpha * als_scores + (1 - alpha) * content_scores

    def get_candidates(
        self,
        user_id: str,
        exclude_items: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get candidate items with ALS and content scores.

        Generates union of top-M from ALS and top-M from content similarity.

        Parameters
        ----------
        user_id : str
            User identifier.
        exclude_items : list, optional
            Item IDs to exclude (e.g., already seen).

        Returns
        -------
        candidate_item_ids : np.ndarray
            Candidate item IDs.
        als_scores : np.ndarray
            ALS scores for candidates (normalized).
        content_scores : np.ndarray
            Content scores for candidates (normalized).
        """
        # Convert user_id to index
        if user_id not in self.user2idx:
            logger.warning(f"User {user_id} not in training set (cold start)")
            # Fall back to content-only
            return self._get_content_candidates(user_id, exclude_items)

        user_idx = self.user2idx[user_id]

        # Exclude items (convert to indices)
        exclude_item_indices = None
        if exclude_items is not None and self.config.exclude_seen:
            exclude_item_indices = np.array([
                self.item2idx[item_id]
                for item_id in exclude_items
                if item_id in self.item2idx
            ])

        # Get top-M from ALS
        als_item_indices, als_raw_scores = self.als_trainer.get_top_k_for_user(
            user_idx,
            k=self.config.candidate_top_m,
            exclude_items=exclude_item_indices,
        )

        # Get top-M from content
        content_item_indices = []
        content_raw_scores = []

        if user_id in self.user_profiles:
            user_profile = self.user_profiles[user_id]

            # Get all item embeddings as matrix
            all_item_ids = list(self.item_embeddings.keys())
            all_item_embs = np.array([self.item_embeddings[iid] for iid in all_item_ids])

            # Filter excluded items
            if exclude_items is not None and self.config.exclude_seen:
                mask = np.array([iid not in exclude_items for iid in all_item_ids])
                all_item_ids = [iid for iid, m in zip(all_item_ids, mask) if m]
                all_item_embs = all_item_embs[mask]

            # Compute similarities
            if len(all_item_ids) > 0:
                similarities = self.bert_embedder.cosine_similarity(user_profile, all_item_embs)

                # Get top-M
                top_m = min(self.config.candidate_top_m, len(similarities))
                top_indices = np.argsort(similarities)[::-1][:top_m]

                for idx in top_indices:
                    item_id = all_item_ids[idx]
                    if item_id in self.item2idx:
                        content_item_indices.append(self.item2idx[item_id])
                        content_raw_scores.append(similarities[idx])

        content_item_indices = np.array(content_item_indices)
        content_raw_scores = np.array(content_raw_scores)

        # Merge candidates (union)
        all_candidate_indices = np.unique(np.concatenate([als_item_indices, content_item_indices]))

        # Get scores for all candidates
        als_scores_full = np.zeros(len(all_candidate_indices))
        content_scores_full = np.zeros(len(all_candidate_indices))

        for i, item_idx in enumerate(all_candidate_indices):
            # ALS score
            if item_idx in als_item_indices:
                als_scores_full[i] = als_raw_scores[np.where(als_item_indices == item_idx)[0][0]]

            # Content score
            if len(content_item_indices) > 0 and item_idx in content_item_indices:
                content_scores_full[i] = content_raw_scores[
                    np.where(content_item_indices == item_idx)[0][0]
                ]

        # Normalize scores
        als_scores_norm = self.normalize_scores(als_scores_full, method=self.config.normalization)
        content_scores_norm = self.normalize_scores(
            content_scores_full, method=self.config.normalization
        )

        # Convert indices to IDs
        candidate_item_ids = np.array([self.idx2item[idx] for idx in all_candidate_indices])

        return candidate_item_ids, als_scores_norm, content_scores_norm

    def _get_content_candidates(
        self,
        user_id: str,
        exclude_items: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get candidates using content-only (for cold-start users).

        Parameters
        ----------
        user_id : str
            User identifier.
        exclude_items : list, optional
            Item IDs to exclude.

        Returns
        -------
        candidate_item_ids : np.ndarray
            Candidate item IDs.
        als_scores : np.ndarray
            Zero scores (no ALS).
        content_scores : np.ndarray
            Content scores (normalized).
        """
        if user_id not in self.user_profiles:
            # No profile either - fall back to popularity
            logger.warning(f"User {user_id} has no profile, using popularity fallback")
            return self._get_popularity_candidates(exclude_items)

        user_profile = self.user_profiles[user_id]

        # Get all item embeddings
        all_item_ids = list(self.item_embeddings.keys())
        all_item_embs = np.array([self.item_embeddings[iid] for iid in all_item_ids])

        # Filter excluded
        if exclude_items is not None and self.config.exclude_seen:
            mask = np.array([iid not in exclude_items for iid in all_item_ids])
            all_item_ids = [iid for iid, m in zip(all_item_ids, mask) if m]
            all_item_embs = all_item_embs[mask]

        # Compute similarities
        similarities = self.bert_embedder.cosine_similarity(user_profile, all_item_embs)

        # Get top-M
        top_m = min(self.config.candidate_top_m, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:top_m]

        candidate_item_ids = np.array([all_item_ids[i] for i in top_indices])
        content_scores = similarities[top_indices]
        content_scores_norm = self.normalize_scores(content_scores, method=self.config.normalization)

        # No ALS scores
        als_scores_norm = np.zeros(len(candidate_item_ids))

        return candidate_item_ids, als_scores_norm, content_scores_norm

    def _get_popularity_candidates(
        self,
        exclude_items: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fall back to popularity-based recommendations (not implemented).

        Returns empty arrays as placeholder.
        """
        logger.warning("Popularity fallback not implemented, returning empty")
        return np.array([]), np.array([]), np.array([])

    def recommend(
        self,
        user_id: str,
        k: int,
        exclude_items: Optional[List[str]] = None,
        alpha: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Generate top-K recommendations for a user.

        Parameters
        ----------
        user_id : str
            User identifier.
        k : int
            Number of recommendations.
        exclude_items : list, optional
            Item IDs to exclude.
        alpha : float, optional
            Blending weight. If None, uses config.alpha.

        Returns
        -------
        pd.DataFrame
            Recommendations with columns: item_id, als_score, content_score, hybrid_score.
        """
        # Get candidates
        candidate_ids, als_scores, content_scores = self.get_candidates(
            user_id, exclude_items
        )

        if len(candidate_ids) == 0:
            logger.warning(f"No candidates for user {user_id}")
            return pd.DataFrame(columns=["item_id", "als_score", "content_score", "hybrid_score"])

        # Blend scores
        hybrid_scores = self.blend_scores(als_scores, content_scores, alpha=alpha)

        # Get top-K
        top_k = min(k, len(hybrid_scores))
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

        # Build result DataFrame
        results = pd.DataFrame({
            "item_id": candidate_ids[top_indices],
            "als_score": als_scores[top_indices],
            "content_score": content_scores[top_indices],
            "hybrid_score": hybrid_scores[top_indices],
        })

        return results

    def batch_recommend(
        self,
        user_ids: List[str],
        k: int,
        exclude_items_map: Optional[Dict[str, List[str]]] = None,
    ) -> pd.DataFrame:
        """
        Generate recommendations for multiple users in batch.

        Parameters
        ----------
        user_ids : list
            List of user identifiers.
        k : int
            Number of recommendations per user.
        exclude_items_map : dict, optional
            Mapping from user_id to list of items to exclude.

        Returns
        -------
        pd.DataFrame
            Recommendations with columns: user_id, item_id, als_score, content_score, hybrid_score.
        """
        logger.info(f"Generating recommendations for {len(user_ids)} users...")

        all_recs = []

        for user_id in user_ids:
            exclude_items = None
            if exclude_items_map is not None:
                exclude_items = exclude_items_map.get(user_id, None)

            recs = self.recommend(user_id, k, exclude_items)
            recs["user_id"] = user_id
            all_recs.append(recs)

        # Concatenate
        all_recs_df = pd.concat(all_recs, ignore_index=True)

        logger.info(f"Done: Generated {len(all_recs_df)} recommendations")

        return all_recs_df

