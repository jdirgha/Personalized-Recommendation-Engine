"""
Train/validation/test splitting utilities.

Implements chronological per-user splits for recommendation evaluation.
"""

from typing import Tuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.logging_utils import setup_logger

logger = setup_logger(__name__)


def chronological_split(
    df: DataFrame,
    val_holdout: int = 1,
    test_holdout: int = 1,
) -> Tuple[DataFrame, DataFrame, DataFrame]:
    """
    Split interactions chronologically per user.

    For each user, the last `test_holdout` interactions go to test set,
    the next `val_holdout` go to validation set, and the rest go to training set.

    Parameters
    ----------
    df : DataFrame
        Interactions DataFrame with columns: user_id, item_id, rating, timestamp.
    val_holdout : int
        Number of most recent interactions per user for validation.
    test_holdout : int
        Number of most recent interactions per user for test.

    Returns
    -------
    train_df : DataFrame
        Training interactions.
    val_df : DataFrame
        Validation interactions.
    test_df : DataFrame
        Test interactions.

    Notes
    -----
    Users with fewer than (val_holdout + test_holdout + 1) interactions
    will not have validation/test samples.
    """
    logger.info("Splitting data chronologically per user...")

    # Add row number within each user (ordered by timestamp)
    window = Window.partitionBy("user_id").orderBy(F.col("timestamp").desc())
    df_ranked = df.withColumn("rank", F.row_number().over(window))

    # Count interactions per user
    user_counts = df.groupBy("user_id").count().withColumnRenamed("count", "user_count")
    df_with_counts = df_ranked.join(user_counts, on="user_id")

    # Split logic:
    # - Test: rank <= test_holdout
    # - Val: test_holdout < rank <= (test_holdout + val_holdout)
    # - Train: rank > (test_holdout + val_holdout)

    test_df = df_with_counts.filter(F.col("rank") <= test_holdout).drop("rank", "user_count")

    val_df = (
        df_with_counts.filter(F.col("rank") > test_holdout)
        .filter(F.col("rank") <= (test_holdout + val_holdout))
        .drop("rank", "user_count")
    )

    train_df = (
        df_with_counts.filter(F.col("rank") > (test_holdout + val_holdout))
        .drop("rank", "user_count")
    )

    logger.info(f"Train interactions: {train_df.count()}")
    logger.info(f"Validation interactions: {val_df.count()}")
    logger.info(f"Test interactions: {test_df.count()}")

    return train_df, val_df, test_df


def random_split(
    df: DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[DataFrame, DataFrame, DataFrame]:
    """
    Split interactions randomly (not recommended for temporal data).

    Parameters
    ----------
    df : DataFrame
        Interactions DataFrame.
    train_ratio : float
        Fraction for training.
    val_ratio : float
        Fraction for validation.
    test_ratio : float
        Fraction for test.
    seed : int
        Random seed.

    Returns
    -------
    train_df : DataFrame
        Training interactions.
    val_df : DataFrame
        Validation interactions.
    test_df : DataFrame
        Test interactions.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    logger.info("Splitting data randomly...")

    # Random split
    train_df, val_df, test_df = df.randomSplit(
        [train_ratio, val_ratio, test_ratio], seed=seed
    )

    logger.info(f"Train interactions: {train_df.count()}")
    logger.info(f"Validation interactions: {val_df.count()}")
    logger.info(f"Test interactions: {test_df.count()}")

    return train_df, val_df, test_df


def get_user_history(
    df: DataFrame,
    user_id: str,
) -> DataFrame:
    """
    Get interaction history for a specific user.

    Parameters
    ----------
    df : DataFrame
        Interactions DataFrame.
    user_id : str
        User identifier.

    Returns
    -------
    DataFrame
        User's interactions, ordered by timestamp.
    """
    return df.filter(F.col("user_id") == user_id).orderBy("timestamp")


def get_test_users(test_df: DataFrame) -> list:
    """
    Get list of unique users in test set.

    Parameters
    ----------
    test_df : DataFrame
        Test interactions DataFrame.

    Returns
    -------
    list
        List of user IDs.
    """
    users = test_df.select("user_id").distinct().collect()
    return [row["user_id"] for row in users]

