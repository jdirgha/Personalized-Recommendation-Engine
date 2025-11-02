"""
Train ALS collaborative filtering model.

Trains and saves ALS model using PySpark.
"""

import argparse

from pyspark.sql import SparkSession

from src.config import load_config
from src.logging_utils import setup_logger
from src.models.als_trainer import ALSTrainer

logger = setup_logger(__name__)


def main():
    """Main ALS training pipeline."""
    parser = argparse.ArgumentParser(description="Train ALS model")
    parser.add_argument("--config", default="conf/config.yaml", help="Config file path")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    logger.info("=" * 60)
    logger.info("ALS Model Training")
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
        # Load training data
        logger.info(f"Loading training data from {config.paths.interactions_train}...")
        train_df = spark.read.parquet(config.paths.interactions_train)

        logger.info(f"Training samples: {train_df.count()}")

        # Load validation data (optional)
        logger.info(f"Loading validation data from {config.paths.interactions_val}...")
        val_df = spark.read.parquet(config.paths.interactions_val)

        logger.info(f"Validation samples: {val_df.count()}")

        # Initialize trainer
        logger.info("\nInitializing ALS trainer...")
        trainer = ALSTrainer(config.als, spark)

        # Train model
        logger.info("\nTraining ALS model...")
        trainer.train(train_df, val_df)

        # Save model
        logger.info(f"\nSaving model to {config.paths.als_model}...")
        trainer.save(config.paths.als_model)

        logger.info("\n" + "=" * 60)
        logger.info("Done: ALS training complete!")
        logger.info("=" * 60)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

