"""
Preprocess raw data: filter, split, and create ID mappings.

Prepares data for model training with Spark.
"""

import argparse

from pyspark.sql import SparkSession

from src.config import load_config
from src.data.preprocess import (
    apply_id_mappings,
    compute_statistics,
    create_id_mappings,
    deduplicate_items,
    filter_interactions,
)
from src.data.splits import chronological_split
from src.io_utils import write_csv, write_parquet
from src.logging_utils import setup_logger

logger = setup_logger(__name__)


def main():
    """Main preprocessing pipeline."""
    parser = argparse.ArgumentParser(description="Preprocess data")
    parser.add_argument("--config", default="conf/config.yaml", help="Config file path")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    logger.info("=" * 60)
    logger.info("Data Preprocessing Pipeline")
    logger.info("=" * 60)

    # Initialize Spark
    logger.info("Initializing Spark...")
    spark = (
        SparkSession.builder
        .master(config.spark.master)
        .appName(config.spark.app_name)
        .config("spark.driver.memory", config.spark.driver_memory)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(config.spark.log_level)

    try:
        # Load raw data
        logger.info(f"Loading raw data from {config.paths.raw_dir}...")

        interactions_df = spark.read.csv(
            config.paths.interactions_raw,
            header=True,
            inferSchema=True,
        )

        items_df = spark.read.csv(
            config.paths.items_raw,
            header=True,
            inferSchema=True,
        )

        logger.info(f"Loaded {interactions_df.count()} interactions")
        logger.info(f"Loaded {items_df.count()} items")

        # Filter interactions
        logger.info("\nFiltering interactions...")
        interactions_filtered = filter_interactions(
            interactions_df,
            min_user_interactions=config.data.min_user_interactions,
            min_item_interactions=config.data.min_item_interactions,
        )

        # Compute statistics
        logger.info("\nComputing statistics...")
        stats = compute_statistics(interactions_filtered)
        for key, value in stats.items():
            logger.info(f"  {key}: {value}")

        # Create ID mappings
        logger.info("\nCreating ID mappings...")
        user_mapping, item_mapping = create_id_mappings(interactions_filtered)

        # Apply ID mappings
        logger.info("Applying ID mappings...")
        interactions_mapped = apply_id_mappings(
            interactions_filtered,
            user_mapping,
            item_mapping,
            spark,
        )

        # Split data
        logger.info("\nSplitting data...")
        train_df, val_df, test_df = chronological_split(
            interactions_mapped,
            val_holdout=config.data.val_holdout_per_user,
            test_holdout=config.data.test_holdout_per_user,
        )

        # Deduplicate items
        logger.info("\nDeduplicating items...")
        items_dedup = deduplicate_items(items_df)

        # Save processed data
        logger.info("\nSaving processed data...")

        # Save interactions (parquet)
        train_df.write.mode("overwrite").parquet(config.paths.interactions_train)
        val_df.write.mode("overwrite").parquet(config.paths.interactions_val)
        test_df.write.mode("overwrite").parquet(config.paths.interactions_test)

        logger.info(f"Done: Saved train interactions to {config.paths.interactions_train}")
        logger.info(f"Done: Saved val interactions to {config.paths.interactions_val}")
        logger.info(f"Done: Saved test interactions to {config.paths.interactions_test}")

        # Save items (parquet)
        items_dedup.write.mode("overwrite").parquet(config.paths.items_processed)
        logger.info(f"Done: Saved items to {config.paths.items_processed}")

        # Save ID mappings (CSV for easy access)
        write_csv(user_mapping, config.paths.user2idx, index=False)
        write_csv(item_mapping, config.paths.item2idx, index=False)

        logger.info(f"Done: Saved user mapping to {config.paths.user2idx}")
        logger.info(f"Done: Saved item mapping to {config.paths.item2idx}")

        logger.info("\n" + "=" * 60)
        logger.info("Done: Preprocessing complete!")
        logger.info("=" * 60)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

