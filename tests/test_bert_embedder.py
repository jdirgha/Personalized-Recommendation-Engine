"""
Tests for BERT embedder.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import BERTConfig, UserProfileConfig
from src.models.bert_embedder import BERTEmbedder


@pytest.fixture
def bert_config():
    """Create BERT config for testing."""
    return BERTConfig(
        model_name="bert-base-uncased",
        max_length=32,
        batch_size=2,
        pooling="mean",
        user_profile=UserProfileConfig(
            use_recency_decay=False,
            recency_lambda=0.001,
        ),
    )


@pytest.fixture
def sample_texts():
    """Sample texts for embedding."""
    return [
        "This is a sample product description.",
        "Another item with different features.",
        "High quality electronics device.",
    ]


@pytest.fixture
def sample_items():
    """Sample items DataFrame."""
    return pd.DataFrame({
        "item_id": ["item1", "item2", "item3"],
        "title": ["Product A", "Product B", "Product C"],
        "description": [
            "Great product for everyone",
            "Amazing features and quality",
            "Best value for money",
        ],
        "category": ["Electronics", "Books", "Clothing"],
    })


@pytest.fixture
def sample_interactions():
    """Sample interactions DataFrame."""
    return pd.DataFrame({
        "user_id": ["user1", "user1", "user2", "user2"],
        "item_id": ["item1", "item2", "item1", "item3"],
        "rating": [1.0, 1.0, 1.0, 1.0],
        "timestamp": [1000, 2000, 1500, 2500],
    })


def test_bert_embedder_initialization(bert_config):
    """Test BERT embedder initialization."""
    embedder = BERTEmbedder(bert_config, device="cpu")

    assert embedder.config == bert_config
    assert embedder.device == "cpu"
    assert embedder.tokenizer is not None
    assert embedder.model is not None


def test_bert_encode_texts(bert_config, sample_texts):
    """Test encoding texts to embeddings."""
    embedder = BERTEmbedder(bert_config, device="cpu")

    embeddings = embedder.encode_texts(sample_texts, show_progress=False)

    # Check shape
    assert embeddings.shape[0] == len(sample_texts)
    assert embeddings.shape[1] == 768  # BERT hidden size

    # Check that embeddings are not all zeros
    assert not np.allclose(embeddings, 0)

    # Check that embeddings are different
    assert not np.allclose(embeddings[0], embeddings[1])


def test_bert_embed_items(bert_config, sample_items):
    """Test embedding items."""
    embedder = BERTEmbedder(bert_config, device="cpu")

    item_ids, embeddings = embedder.embed_items(sample_items)

    # Check output
    assert len(item_ids) == len(sample_items)
    assert embeddings.shape[0] == len(sample_items)
    assert embeddings.shape[1] == 768

    # Check that item IDs match
    assert list(item_ids) == list(sample_items["item_id"])


def test_bert_mean_pooling(bert_config):
    """Test mean pooling operation."""
    embedder = BERTEmbedder(bert_config, device="cpu")

    # Create dummy tensors
    batch_size, seq_len, hidden_dim = 2, 10, 768

    token_embeddings = torch.randn(batch_size, seq_len, hidden_dim)
    attention_mask = torch.ones(batch_size, seq_len)

    # Set some tokens to be padding (mask = 0)
    attention_mask[:, 5:] = 0

    pooled = embedder.mean_pooling(token_embeddings, attention_mask)

    # Check shape
    assert pooled.shape == (batch_size, hidden_dim)

    # Check that pooling worked (not all zeros)
    assert not torch.allclose(pooled, torch.zeros_like(pooled))


def test_bert_cosine_similarity(bert_config):
    """Test cosine similarity computation."""
    embedder = BERTEmbedder(bert_config, device="cpu")

    # Create dummy embeddings
    query = np.random.randn(768)
    candidates = np.random.randn(5, 768)

    similarities = embedder.cosine_similarity(query, candidates)

    # Check shape
    assert similarities.shape == (5,)

    # Check that similarities are in [-1, 1]
    assert all(-1.0 <= s <= 1.0 for s in similarities)


def test_bert_cosine_similarity_identical(bert_config):
    """Test cosine similarity with identical vectors."""
    embedder = BERTEmbedder(bert_config, device="cpu")

    # Create identical vectors
    query = np.random.randn(768)
    candidates = np.array([query, query])

    similarities = embedder.cosine_similarity(query, candidates)

    # Similarity with itself should be ~1.0
    assert all(np.isclose(s, 1.0, atol=1e-6) for s in similarities)


def test_bert_create_user_profiles(bert_config, sample_interactions):
    """Test creating user profile embeddings."""
    embedder = BERTEmbedder(bert_config, device="cpu")

    # Create dummy item embeddings
    item_embeddings = {
        "item1": np.random.randn(768),
        "item2": np.random.randn(768),
        "item3": np.random.randn(768),
    }

    user_ids, profiles = embedder.create_user_profiles(
        sample_interactions,
        item_embeddings,
        use_recency_decay=False,
    )

    # Check output
    assert len(user_ids) == 2  # user1 and user2
    assert profiles.shape[0] == 2
    assert profiles.shape[1] == 768

    # Check that profiles are not all zeros
    assert not np.allclose(profiles, 0)


def test_bert_get_top_k_similar(bert_config):
    """Test getting top-K most similar items."""
    embedder = BERTEmbedder(bert_config, device="cpu")

    # Create dummy embeddings
    query = np.random.randn(768)
    candidates = np.random.randn(10, 768)

    top_indices, top_scores = embedder.get_top_k_similar(query, candidates, k=3)

    # Check output
    assert len(top_indices) == 3
    assert len(top_scores) == 3

    # Check that scores are sorted descending
    assert top_scores[0] >= top_scores[1] >= top_scores[2]

    # Check that indices are valid
    assert all(0 <= idx < 10 for idx in top_indices)


@pytest.mark.parametrize("pooling_method", ["mean", "cls", "max"])
def test_bert_pooling_methods(bert_config, sample_texts, pooling_method):
    """Test different pooling methods."""
    bert_config.pooling = pooling_method
    embedder = BERTEmbedder(bert_config, device="cpu")

    embeddings = embedder.encode_texts(sample_texts, show_progress=False)

    # Check that embeddings are generated
    assert embeddings.shape[0] == len(sample_texts)
    assert embeddings.shape[1] == 768
    assert not np.allclose(embeddings, 0)

