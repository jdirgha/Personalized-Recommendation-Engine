"""
Evaluate recommendation models on validation and test sets.

Compares ALS, content-based, and hybrid strategies.
"""

import argparse

import pandas as pd
from pyspark.sql import SparkSession

from src.config import load_config
from src.evaluation.offline_eval import OfflineEvaluator
from src.io_utils import load_npz, read_csv, read_parquet
from src.logging_utils import setup_logger
from src.models.als_trainer import ALSTrainer
from src.models.bert_embedder import BERTEmbedder
from src.models.hybrid_ranker import HybridRanker

logger = setup_logger(__name__)


def main():
    """Main evaluation pipeline."""
    parser = argparse.ArgumentParser(description="Evaluate models")
    parser.add_argument("--config", default="conf/config.yaml", help="Config file path")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Evaluation split")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    logger.info("=" * 60)
    logger.info(f"Model Evaluation ({args.split.upper()} set)")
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
        # Load evaluation split
        if args.split == "val":
            eval_path = config.paths.interactions_val
        else:
            eval_path = config.paths.interactions_test

        logger.info(f"\nLoading evaluation data from {eval_path}...")
        eval_df = read_parquet(eval_path)
        logger.info(f"Loaded {len(eval_df)} interactions")

        # Initialize evaluator
        logger.info("Initializing evaluator...")
        evaluator = OfflineEvaluator(eval_df, ks=config.evaluation.ks)

        # Load models
        logger.info("\nLoading models...")

        # ALS
        logger.info("  Loading ALS model...")
        als_trainer = ALSTrainer(config.als, spark)
        als_trainer.load(config.paths.als_model)

        # BERT embeddings
        logger.info("  Loading BERT embeddings...")
        item_emb_data = load_npz(config.paths.item_embeddings)
        item_ids = item_emb_data["item_ids"]
        item_embeddings_matrix = item_emb_data["embeddings"]
        item_embeddings = {
            item_id: item_embeddings_matrix[i] for i, item_id in enumerate(item_ids)
        }

        user_emb_data = load_npz(config.paths.user_embeddings)
        user_ids = user_emb_data["user_ids"]
        user_profiles_matrix = user_emb_data["embeddings"]
        user_profiles = {
            user_id: user_profiles_matrix[i] for i, user_id in enumerate(user_ids)
        }

        # ID mappings
        logger.info("  Loading ID mappings...")
        user2idx_df = read_csv(config.paths.user2idx)
        item2idx_df = read_csv(config.paths.item2idx)

        user2idx = dict(zip(user2idx_df["user_id"], user2idx_df["user_idx"]))
        item2idx = dict(zip(item2idx_df["item_id"], item2idx_df["item_idx"]))
        idx2item = {v: k for k, v in item2idx.items()}

        # BERT embedder
        bert_embedder = BERTEmbedder(config.bert)

        # Hybrid ranker
        logger.info("  Initializing hybrid ranker...")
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
        train_df = read_parquet(config.paths.interactions_train)
        exclude_map = {}
        for user_id, group in train_df.groupby("user_id"):
            exclude_map[user_id] = group["item_id"].tolist()

        # Generate recommendations for each strategy
        logger.info("\nGenerating recommendations...")

        # Get test users
        test_users = eval_df["user_id"].unique().tolist()
        logger.info(f"Test users: {len(test_users)}")

        # Use max K for generation
        max_k = max(config.evaluation.ks)

        # Strategy 1: ALS-only
        logger.info("\n1. Generating ALS recommendations...")
        als_recs = hybrid_ranker.batch_recommend(
            user_ids=test_users,
            k=max_k,
            exclude_items_map=exclude_map,
        )
        # Override to use ALS scores
        als_recs = als_recs.sort_values(["user_id", "als_score"], ascending=[True, False])

        # Strategy 2: Content-only
        logger.info("2. Generating content-based recommendations...")
        content_recs = hybrid_ranker.batch_recommend(
            user_ids=test_users,
            k=max_k,
            exclude_items_map=exclude_map,
        )
        # Override to use content scores
        content_recs = content_recs.sort_values(["user_id", "content_score"], ascending=[True, False])

        # Strategy 3: Hybrid
        logger.info("3. Generating hybrid recommendations...")
        hybrid_recs = hybrid_ranker.batch_recommend(
            user_ids=test_users,
            k=max_k,
            exclude_items_map=exclude_map,
        )
        # Already sorted by hybrid score

        # Evaluate strategies
        logger.info("\n" + "=" * 60)
        logger.info("Evaluation Results")
        logger.info("=" * 60)

        strategies = {
            "ALS": als_recs,
            "Content": content_recs,
            "Hybrid": hybrid_recs,
        }

        comparison_df = evaluator.compare_strategies(strategies)

        # Generate report
        logger.info(f"\nGenerating report to {config.paths.metrics_report}...")
        evaluator.generate_report(comparison_df, config.paths.metrics_report)

        # Display summary
        logger.info("\n" + "=" * 60)
        logger.info("Summary")
        logger.info("=" * 60)

        for k in config.evaluation.ks:
            logger.info(f"\n@ K={k}:")
            k_df = comparison_df[comparison_df["k"] == k]
            for _, row in k_df.iterrows():
                logger.info(
                    f"  {row['strategy']:10s} - "
                    f"Recall: {row['recall']:.4f}, "
                    f"MAP: {row['map']:.4f}, "
                    f"NDCG: {row['ndcg']:.4f}"
                )

        logger.info("\n" + "=" * 60)
        logger.info("Done: Evaluation complete!")
        logger.info(f"Full report: {config.paths.metrics_report}")
        logger.info("=" * 60)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

