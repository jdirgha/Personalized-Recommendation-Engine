"""
Build hybrid recommendations by combining ALS and BERT signals.

Generates and saves hybrid recommendations for all users.
"""

import argparse

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

from src.config import load_config
from src.io_utils import load_npz, read_csv, read_parquet
from src.logging_utils import setup_logger
from src.models.als_trainer import ALSTrainer
from src.models.bert_embedder import BERTEmbedder
from src.models.hybrid_ranker import HybridRanker

logger = setup_logger(__name__)


def main():
    """Main hybrid training pipeline."""
    parser = argparse.ArgumentParser(description="Build hybrid recommendations")
    parser.add_argument("--config", default="conf/config.yaml", help="Config file path")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    logger.info("=" * 60)
    logger.info("Hybrid Recommendation Generation")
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
        # Load ALS model
        logger.info(f"\nLoading ALS model from {config.paths.als_model}...")
        als_trainer = ALSTrainer(config.als, spark)
        als_trainer.load(config.paths.als_model)

        # Load BERT embeddings
        logger.info(f"Loading item embeddings from {config.paths.item_embeddings}...")
        item_emb_data = load_npz(config.paths.item_embeddings)
        item_ids = item_emb_data["item_ids"]
        item_embeddings_matrix = item_emb_data["embeddings"]
        item_embeddings = {
            item_id: item_embeddings_matrix[i] for i, item_id in enumerate(item_ids)
        }

        logger.info(f"Loading user profiles from {config.paths.user_embeddings}...")
        user_emb_data = load_npz(config.paths.user_embeddings)
        user_ids = user_emb_data["user_ids"]
        user_profiles_matrix = user_emb_data["embeddings"]
        user_profiles = {
            user_id: user_profiles_matrix[i] for i, user_id in enumerate(user_ids)
        }

        # Load ID mappings
        logger.info("Loading ID mappings...")
        user2idx_df = read_csv(config.paths.user2idx)
        item2idx_df = read_csv(config.paths.item2idx)

        user2idx = dict(zip(user2idx_df["user_id"], user2idx_df["user_idx"]))
        item2idx = dict(zip(item2idx_df["item_id"], item2idx_df["item_idx"]))
        idx2item = {v: k for k, v in item2idx.items()}

        # Initialize BERT embedder (for similarity computation)
        logger.info("Initializing BERT embedder...")
        bert_embedder = BERTEmbedder(config.bert)

        # Initialize hybrid ranker
        logger.info("Initializing hybrid ranker...")
        hybrid_ranker = HybridRanker(
            config=config.hybrid,
            als_trainer=als_trainer,
            bert_embedder=bert_embedder,
            item_embeddings=item_embeddings,
            user_profiles=user_profiles,
            user2idx=user2idx,
            item2idx=item2idx,
            idx2item=idx2item,
        )

        # Load training interactions for exclusion
        logger.info(f"Loading training interactions from {config.paths.interactions_train}...")
        train_df = read_parquet(config.paths.interactions_train)

        # Build exclusion map
        exclude_map = {}
        for user_id, group in train_df.groupby("user_id"):
            exclude_map[user_id] = group["item_id"].tolist()

        # Generate recommendations for all users
        logger.info(f"\nGenerating top-{config.hybrid.top_k} recommendations for all users...")

        all_user_ids = list(user2idx.keys())
        logger.info(f"Total users: {len(all_user_ids)}")

        # Batch generate
        hybrid_recs = hybrid_ranker.batch_recommend(
            user_ids=all_user_ids,
            k=config.hybrid.top_k,
            exclude_items_map=exclude_map,
        )

        # Save recommendations
        logger.info(f"\nSaving recommendations to {config.paths.hybrid_recs}...")
        hybrid_recs.to_parquet(config.paths.hybrid_recs, index=False)

        logger.info(f"Done: Saved {len(hybrid_recs)} recommendations")

        logger.info("\n" + "=" * 60)
        logger.info("Done: Hybrid recommendation generation complete!")
        logger.info("=" * 60)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

