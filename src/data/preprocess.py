"""
Data preprocessing utilities using PySpark.

Handles filtering, ID mapping, and preparing data for model training.
"""

from typing import Dict, Tuple

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.logging_utils import setup_logger

logger = setup_logger(__name__)


def filter_interactions(
    df: DataFrame,
    min_user_interactions: int = 5,
    min_item_interactions: int = 5,
) -> DataFrame:
    """
    Filter users and items with too few interactions.

    Parameters
    ----------
    df : DataFrame
        Spark DataFrame with columns: user_id, item_id, rating, timestamp.
    min_user_interactions : int
        Minimum interactions per user.
    min_item_interactions : int
        Minimum interactions per item.

    Returns
    -------
    DataFrame
        Filtered DataFrame.
    """
    logger.info(f"Initial interactions: {df.count()}")

    # Count interactions per user and item
    user_counts = df.groupBy("user_id").count().withColumnRenamed("count", "user_count")
    item_counts = df.groupBy("item_id").count().withColumnRenamed("count", "item_count")

    # Join and filter
    df_filtered = (
        df.join(user_counts, on="user_id")
        .join(item_counts, on="item_id")
        .filter(F.col("user_count") >= min_user_interactions)
        .filter(F.col("item_count") >= min_item_interactions)
        .drop("user_count", "item_count")
    )

    logger.info(f"Filtered interactions: {df_filtered.count()}")
    logger.info(f"Unique users: {df_filtered.select('user_id').distinct().count()}")
    logger.info(f"Unique items: {df_filtered.select('item_id').distinct().count()}")

    return df_filtered


def create_id_mappings(
    df: DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create contiguous integer mappings for user and item IDs.

    ALS requires integer indices starting from 0.

    Parameters
    ----------
    df : DataFrame
        Spark DataFrame with user_id and item_id columns.

    Returns
    -------
    user_mapping : pd.DataFrame
        DataFrame with columns [user_id, user_idx].
    item_mapping : pd.DataFrame
        DataFrame with columns [item_id, item_idx].
    """
    # Get unique users and items
    users = df.select("user_id").distinct().collect()
    items = df.select("item_id").distinct().collect()

    # Create mappings
    user_mapping = pd.DataFrame(
        {
            "user_id": [row["user_id"] for row in users],
            "user_idx": range(len(users)),
        }
    )

    item_mapping = pd.DataFrame(
        {
            "item_id": [row["item_id"] for row in items],
            "item_idx": range(len(items)),
        }
    )

    logger.info(f"Created user mapping: {len(user_mapping)} users")
    logger.info(f"Created item mapping: {len(item_mapping)} items")

    return user_mapping, item_mapping


def apply_id_mappings(
    df: DataFrame,
    user_mapping: pd.DataFrame,
    item_mapping: pd.DataFrame,
    spark: SparkSession,
) -> DataFrame:
    """
    Apply ID mappings to interactions DataFrame.

    Parameters
    ----------
    df : DataFrame
        Interactions with original user_id and item_id.
    user_mapping : pd.DataFrame
        User ID to index mapping.
    item_mapping : pd.DataFrame
        Item ID to index mapping.
    spark : SparkSession
        Spark session.

    Returns
    -------
    DataFrame
        DataFrame with user_idx and item_idx columns added.
    """
    # Convert pandas to Spark DataFrames
    user_mapping_spark = spark.createDataFrame(user_mapping)
    item_mapping_spark = spark.createDataFrame(item_mapping)

    # Join mappings
    df_mapped = (
        df.join(user_mapping_spark, on="user_id")
        .join(item_mapping_spark, on="item_id")
    )

    return df_mapped


def deduplicate_items(df: DataFrame) -> DataFrame:
    """
    Deduplicate items by keeping the first occurrence.

    For datasets where items may have multiple entries (e.g., multiple reviews),
    keep one representative row.

    Parameters
    ----------
    df : DataFrame
        Items DataFrame.

    Returns
    -------
    DataFrame
        Deduplicated items.
    """
    initial_count = df.count()

    # Keep first occurrence of each item_id
    window = Window.partitionBy("item_id").orderBy("item_id")
    df_dedup = df.withColumn("row_num", F.row_number().over(window)).filter(
        F.col("row_num") == 1
    ).drop("row_num")

    final_count = df_dedup.count()
    logger.info(f"Deduplicated items: {initial_count} -> {final_count}")

    return df_dedup


def compute_statistics(df: DataFrame) -> Dict[str, float]:
    """
    Compute basic statistics on interactions DataFrame.

    Parameters
    ----------
    df : DataFrame
        Interactions DataFrame.

    Returns
    -------
    dict
        Dictionary of statistics.
    """
    stats = {}

    stats["n_interactions"] = df.count()
    stats["n_users"] = df.select("user_id").distinct().count()
    stats["n_items"] = df.select("item_id").distinct().count()

    # Compute sparsity
    sparsity = 1 - (stats["n_interactions"] / (stats["n_users"] * stats["n_items"]))
    stats["sparsity"] = sparsity

    # Rating statistics
    rating_stats = df.select(
        F.mean("rating").alias("mean_rating"),
        F.stddev("rating").alias("std_rating"),
        F.min("rating").alias("min_rating"),
        F.max("rating").alias("max_rating"),
    ).collect()[0]

    stats.update(rating_stats.asDict())

    return stats

