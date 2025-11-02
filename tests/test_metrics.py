"""
Tests for evaluation metrics.
"""

import pytest

from src.evaluation.metrics import (
    average_precision_at_k,
    dcg_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_precision_at_k():
    """Test Precision@K calculation."""
    recommended = ["item1", "item2", "item3", "item4", "item5"]
    relevant = {"item2", "item4"}

    # P@3 = 1/3 (only item2 is relevant in top-3)
    assert precision_at_k(recommended, relevant, 3) == pytest.approx(1 / 3)

    # P@5 = 2/5 (item2 and item4 are relevant)
    assert precision_at_k(recommended, relevant, 5) == pytest.approx(2 / 5)

    # Empty relevant set
    assert precision_at_k(recommended, set(), 5) == 0.0


def test_recall_at_k():
    """Test Recall@K calculation."""
    recommended = ["item1", "item2", "item3", "item4", "item5"]
    relevant = {"item2", "item4"}

    # R@3 = 1/2 (1 out of 2 relevant items in top-3)
    assert recall_at_k(recommended, relevant, 3) == pytest.approx(0.5)

    # R@5 = 2/2 (all relevant items in top-5)
    assert recall_at_k(recommended, relevant, 5) == pytest.approx(1.0)

    # Empty relevant set
    assert recall_at_k(recommended, set(), 5) == 0.0


def test_average_precision_at_k():
    """Test Average Precision@K calculation."""
    recommended = ["item1", "item2", "item3", "item4", "item5"]
    relevant = {"item2", "item4"}

    # AP@5 = (1/2 + 2/4) / 2 = (0.5 + 0.5) / 2 = 0.5
    assert average_precision_at_k(recommended, relevant, 5) == pytest.approx(0.5)

    # No relevant items
    assert average_precision_at_k(recommended, set(), 5) == 0.0

    # All relevant at top
    recommended_perfect = ["item2", "item4", "item1", "item3", "item5"]
    # AP = (1/1 + 2/2) / 2 = (1.0 + 1.0) / 2 = 1.0
    assert average_precision_at_k(recommended_perfect, relevant, 5) == pytest.approx(1.0)


def test_dcg_at_k():
    """Test DCG@K calculation."""
    recommended = ["item1", "item2", "item3", "item4", "item5"]
    relevant = {"item2", "item4"}

    # DCG@5 = 1/log2(3) + 1/log2(5) = 1/1.585 + 1/2.322 ≈ 0.631 + 0.431 ≈ 1.062
    dcg = dcg_at_k(recommended, relevant, 5)
    assert dcg > 1.0 and dcg < 1.1

    # Empty relevant set
    assert dcg_at_k(recommended, set(), 5) == 0.0


def test_ndcg_at_k():
    """Test NDCG@K calculation."""
    recommended = ["item1", "item2", "item3", "item4", "item5"]
    relevant = {"item2", "item4"}

    # NDCG should be between 0 and 1
    ndcg = ndcg_at_k(recommended, relevant, 5)
    assert 0.0 <= ndcg <= 1.0

    # Perfect ranking should give NDCG = 1.0
    recommended_perfect = ["item2", "item4", "item1", "item3", "item5"]
    assert ndcg_at_k(recommended_perfect, relevant, 5) == pytest.approx(1.0)

    # Empty relevant set
    assert ndcg_at_k(recommended, set(), 5) == 0.0


def test_metrics_with_edge_cases():
    """Test metrics with edge cases."""
    recommended = ["item1", "item2"]
    relevant = {"item3", "item4"}

    # No overlap - all metrics should be 0
    assert precision_at_k(recommended, relevant, 2) == 0.0
    assert recall_at_k(recommended, relevant, 2) == 0.0
    assert average_precision_at_k(recommended, relevant, 2) == 0.0
    assert ndcg_at_k(recommended, relevant, 2) == 0.0

    # K larger than recommended list
    recommended_short = ["item1"]
    relevant_short = {"item1"}
    assert precision_at_k(recommended_short, relevant_short, 10) == pytest.approx(1.0)
    assert recall_at_k(recommended_short, relevant_short, 10) == pytest.approx(1.0)


def test_metrics_consistency():
    """Test that metrics are consistent across different K values."""
    recommended = ["item1", "item2", "item3", "item4", "item5"]
    relevant = {"item1", "item3", "item5"}

    # Recall should be non-decreasing with increasing K
    recall_k3 = recall_at_k(recommended, relevant, 3)
    recall_k5 = recall_at_k(recommended, relevant, 5)
    assert recall_k5 >= recall_k3

    # Precision can vary but should be reasonable
    precision_k3 = precision_at_k(recommended, relevant, 3)
    precision_k5 = precision_at_k(recommended, relevant, 5)
    assert 0.0 <= precision_k3 <= 1.0
    assert 0.0 <= precision_k5 <= 1.0

