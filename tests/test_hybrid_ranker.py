"""
Tests for hybrid ranker.
"""

import numpy as np
import pytest

from src.config import HybridConfig
from src.models.hybrid_ranker import HybridRanker


@pytest.fixture
def hybrid_config():
    """Create hybrid config for testing."""
    return HybridConfig(
        alpha=0.6,
        candidate_top_m=10,
        top_k=5,
        normalization="minmax",
        exclude_seen=True,
    )


def test_normalize_scores_minmax(hybrid_config):
    """Test min-max normalization."""
    # Create a mock ranker (we only need the config)
    ranker = HybridRanker(
        config=hybrid_config,
        als_trainer=None,
        bert_embedder=None,
        item_embeddings={},
        user_profiles={},
        user2idx={},
        item2idx={},
        idx2item={},
    )

    scores = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    normalized = ranker.normalize_scores(scores, method="minmax")

    # Check range [0, 1]
    assert np.min(normalized) == pytest.approx(0.0)
    assert np.max(normalized) == pytest.approx(1.0)

    # Check order preserved
    assert normalized[3] > normalized[4] > normalized[1] > normalized[2] > normalized[0]


def test_normalize_scores_zscore(hybrid_config):
    """Test z-score normalization."""
    ranker = HybridRanker(
        config=hybrid_config,
        als_trainer=None,
        bert_embedder=None,
        item_embeddings={},
        user_profiles={},
        user2idx={},
        item2idx={},
        idx2item={},
    )

    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    normalized = ranker.normalize_scores(scores, method="zscore")

    # Check that normalization was applied
    assert not np.allclose(normalized, scores)

    # Check range [0, 1] after z-score + scaling
    assert np.all(normalized >= 0.0)
    assert np.all(normalized <= 1.0)


def test_normalize_scores_edge_cases(hybrid_config):
    """Test normalization edge cases."""
    ranker = HybridRanker(
        config=hybrid_config,
        als_trainer=None,
        bert_embedder=None,
        item_embeddings={},
        user_profiles={},
        user2idx={},
        item2idx={},
        idx2item={},
    )

    # All same values
    scores = np.array([5.0, 5.0, 5.0])
    normalized = ranker.normalize_scores(scores, method="minmax")
    # Should return 0.5 for all values
    assert np.allclose(normalized, 0.5)

    # Empty array
    scores = np.array([])
    normalized = ranker.normalize_scores(scores, method="minmax")
    assert len(normalized) == 0


def test_blend_scores(hybrid_config):
    """Test score blending."""
    ranker = HybridRanker(
        config=hybrid_config,
        als_trainer=None,
        bert_embedder=None,
        item_embeddings={},
        user_profiles={},
        user2idx={},
        item2idx={},
        idx2item={},
    )

    als_scores = np.array([0.8, 0.6, 0.4])
    content_scores = np.array([0.3, 0.5, 0.7])

    # Blend with alpha=0.6 (60% ALS, 40% content)
    blended = ranker.blend_scores(als_scores, content_scores, alpha=0.6)

    expected = 0.6 * als_scores + 0.4 * content_scores
    assert np.allclose(blended, expected)


def test_blend_scores_alpha_extremes(hybrid_config):
    """Test blending at alpha extremes."""
    ranker = HybridRanker(
        config=hybrid_config,
        als_trainer=None,
        bert_embedder=None,
        item_embeddings={},
        user_profiles={},
        user2idx={},
        item2idx={},
        idx2item={},
    )

    als_scores = np.array([0.8, 0.6, 0.4])
    content_scores = np.array([0.3, 0.5, 0.7])

    # alpha=1.0 (ALS only)
    blended = ranker.blend_scores(als_scores, content_scores, alpha=1.0)
    assert np.allclose(blended, als_scores)

    # alpha=0.0 (content only)
    blended = ranker.blend_scores(als_scores, content_scores, alpha=0.0)
    assert np.allclose(blended, content_scores)


def test_hybrid_ranker_initialization(hybrid_config):
    """Test hybrid ranker initialization."""
    ranker = HybridRanker(
        config=hybrid_config,
        als_trainer=None,
        bert_embedder=None,
        item_embeddings={},
        user_profiles={},
        user2idx={},
        item2idx={},
        idx2item={},
    )

    assert ranker.config == hybrid_config
    assert ranker.alpha == 0.6


def test_normalize_scores_invalid_method(hybrid_config):
    """Test normalization with invalid method."""
    ranker = HybridRanker(
        config=hybrid_config,
        als_trainer=None,
        bert_embedder=None,
        item_embeddings={},
        user_profiles={},
        user2idx={},
        item2idx={},
        idx2item={},
    )

    scores = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        ranker.normalize_scores(scores, method="invalid")


def test_blend_scores_mismatched_lengths(hybrid_config):
    """Test blending with mismatched array lengths."""
    ranker = HybridRanker(
        config=hybrid_config,
        als_trainer=None,
        bert_embedder=None,
        item_embeddings={},
        user_profiles={},
        user2idx={},
        item2idx={},
        idx2item={},
    )

    als_scores = np.array([0.8, 0.6])
    content_scores = np.array([0.3, 0.5, 0.7])

    # This should raise an error due to shape mismatch
    with pytest.raises(ValueError):
        ranker.blend_scores(als_scores, content_scores)

