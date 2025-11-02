"""
Tests for ALS trainer.
"""

import numpy as np
import pytest
from pyspark.sql import SparkSession

from src.config import ALSConfig
from src.models.als_trainer import ALSTrainer


@pytest.fixture(scope="module")
def spark():
    """Create Spark session for tests."""
    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("test")
        .config("spark.driver.memory", "1g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    yield spark
    spark.stop()


@pytest.fixture
def als_config():
    """Create ALS config for testing."""
    return ALSConfig(
        implicit=True,
        rank=8,
        reg_param=0.1,
        alpha_implicit=1.0,
        max_iter=5,
        nonnegative=True,
        cold_start_strategy="drop",
    )


@pytest.fixture
def sample_data(spark):
    """Create sample interaction data."""
    data = [
        (0, 0, 1.0),
        (0, 1, 1.0),
        (0, 2, 1.0),
        (1, 1, 1.0),
        (1, 2, 1.0),
        (1, 3, 1.0),
        (2, 0, 1.0),
        (2, 2, 1.0),
        (2, 3, 1.0),
    ]
    return spark.createDataFrame(data, ["user_idx", "item_idx", "rating"])


def test_als_trainer_initialization(als_config, spark):
    """Test ALS trainer initialization."""
    trainer = ALSTrainer(als_config, spark)

    assert trainer.config == als_config
    assert trainer.spark == spark
    assert trainer.model is None
    assert trainer.user_factors is None
    assert trainer.item_factors is None


def test_als_trainer_fit(als_config, spark, sample_data):
    """Test ALS model training."""
    trainer = ALSTrainer(als_config, spark)

    # Train model
    model = trainer.train(sample_data)

    assert model is not None
    assert trainer.model is not None

    # Check that factors were extracted
    assert trainer.user_factors is not None
    assert trainer.item_factors is not None

    # Check factor dimensions
    assert trainer.user_factors.shape[0] == 3  # 3 users
    assert trainer.item_factors.shape[0] == 4  # 4 items

    # Check rank
    assert len(trainer.user_factors.iloc[0]["features"]) == als_config.rank


def test_als_trainer_score(als_config, spark, sample_data):
    """Test scoring with ALS."""
    trainer = ALSTrainer(als_config, spark)
    trainer.train(sample_data)

    # Score some items for user 0
    item_indices = np.array([0, 1, 2, 3])
    scores = trainer.score_user_items(0, item_indices)

    assert len(scores) == 4
    assert all(isinstance(s, (float, np.floating)) for s in scores)

    # Scores should be non-negative (due to nonnegative constraint)
    assert all(s >= 0 for s in scores)


def test_als_trainer_top_k(als_config, spark, sample_data):
    """Test top-K recommendation."""
    trainer = ALSTrainer(als_config, spark)
    trainer.train(sample_data)

    # Get top-2 for user 0
    top_items, top_scores = trainer.get_top_k_for_user(0, k=2)

    assert len(top_items) == 2
    assert len(top_scores) == 2

    # Scores should be sorted descending
    assert top_scores[0] >= top_scores[1]


def test_als_trainer_top_k_with_exclusion(als_config, spark, sample_data):
    """Test top-K recommendation with exclusion."""
    trainer = ALSTrainer(als_config, spark)
    trainer.train(sample_data)

    # Exclude item 0
    exclude_items = np.array([0])
    top_items, top_scores = trainer.get_top_k_for_user(0, k=2, exclude_items=exclude_items)

    assert len(top_items) == 2
    assert 0 not in top_items  # Item 0 should be excluded


def test_als_trainer_cold_start(als_config, spark, sample_data):
    """Test cold start scenario (unknown user)."""
    trainer = ALSTrainer(als_config, spark)
    trainer.train(sample_data)

    # Score for unknown user (e.g., user 999)
    item_indices = np.array([0, 1, 2])
    scores = trainer.score_user_items(999, item_indices)

    # Should return zeros for cold start
    assert len(scores) == 3
    assert all(s == 0.0 for s in scores)


def test_als_explicit_mode(spark, sample_data):
    """Test ALS in explicit feedback mode."""
    explicit_config = ALSConfig(
        implicit=False,  # Explicit mode
        rank=8,
        reg_param=0.1,
        alpha_implicit=1.0,
        max_iter=5,
        nonnegative=False,
        cold_start_strategy="drop",
    )

    trainer = ALSTrainer(explicit_config, spark)
    model = trainer.train(sample_data)

    assert model is not None
    assert trainer.user_factors is not None
    assert trainer.item_factors is not None

