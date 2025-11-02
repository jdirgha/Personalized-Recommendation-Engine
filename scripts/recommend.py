"""
CLI tool for generating recommendations for a specific user.

Useful for quick testing and debugging.
"""

import argparse

from pyspark.sql import SparkSession

from src.config import load_config
from src.io_utils import load_npz, read_csv, read_parquet
from src.logging_utils import setup_logger
from src.models.als_trainer import ALSTrainer
from src.models.bert_embedder import BERTEmbedder
from src.models.hybrid_ranker import HybridRanker

logger = setup_logger(__name__)


def main():
    """Main recommendation CLI."""
    parser = argparse.ArgumentParser(description="Generate recommendations for a user")
    parser.add_argument("--config", default="conf/config.yaml", help="Config file path")
    parser.add_argument("--user_id", required=True, help="User ID")
    parser.add_argument("--k", type=int, default=20, help="Number of recommendations")
    parser.add_argument(
        "--strategy",
        default="hybrid",
        choices=["hybrid", "als", "content"],
        help="Recommendation strategy",
    )
    parser.add_argument("--alpha", type=float, help="Blending weight (for hybrid)")
    parser.add_argument("--no_exclude_seen", action="store_true", help="Include already-seen items")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    logger.info("=" * 60)
    logger.info(f"Recommendations for User: {args.user_id}")
    logger.info("=" * 60)

    # Initialize Spark
    spark = (
        SparkSession.builder
        .master(config.spark.master)
        .appName(config.spark.app_name)
        .config("spark.driver.memory", config.spark.driver_memory)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(config.spark.log_level)

    try:
        # Load models
        logger.info("Loading models...")

        als_trainer = ALSTrainer(config.als, spark)
        als_trainer.load(config.paths.als_model)

        item_emb_data = load_npz(config.paths.item_embeddings)
        item_embeddings = {
            item_id: item_emb_data["embeddings"][i]
            for i, item_id in enumerate(item_emb_data["item_ids"])
        }

        user_emb_data = load_npz(config.paths.user_embeddings)
        user_profiles = {
            user_id: user_emb_data["embeddings"][i]
            for i, user_id in enumerate(user_emb_data["user_ids"])
        }

        user2idx_df = read_csv(config.paths.user2idx)
        item2idx_df = read_csv(config.paths.item2idx)

        user2idx = dict(zip(user2idx_df["user_id"], user2idx_df["user_idx"]))
        item2idx = dict(zip(item2idx_df["item_id"], item2idx_df["item_idx"]))
        idx2item = {v: k for k, v in item2idx.items()}

        bert_embedder = BERTEmbedder(config.bert)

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

        # Get user history
        train_df = read_parquet(config.paths.interactions_train)
        user_history = train_df[train_df["user_id"] == args.user_id]["item_id"].tolist()

        if len(user_history) > 0:
            logger.info(f"\nUser has {len(user_history)} interactions in training set")
        else:
            logger.info("\nUser is new (no training interactions)")

        # Exclusion list
        exclude_items = None if args.no_exclude_seen else user_history

        # Generate recommendations
        logger.info(f"\nGenerating top-{args.k} {args.strategy} recommendations...")

        alpha = args.alpha if args.alpha is not None else config.hybrid.alpha

        if args.strategy == "hybrid":
            recs = hybrid_ranker.recommend(args.user_id, args.k, exclude_items, alpha=alpha)
        elif args.strategy == "als":
            recs = hybrid_ranker.recommend(args.user_id, args.k, exclude_items, alpha=1.0)
        else:  # content
            recs = hybrid_ranker.recommend(args.user_id, args.k, exclude_items, alpha=0.0)

        # Load item metadata
        items_df = read_parquet(config.paths.items_processed)
        items_dict = {row["item_id"]: row for _, row in items_df.iterrows()}

        # Display recommendations
        logger.info("\n" + "=" * 60)
        logger.info("Recommendations")
        logger.info("=" * 60)

        for idx, row in recs.iterrows():
            item_id = row["item_id"]
            item_info = items_dict.get(item_id, {})

            logger.info(f"\n{idx + 1}. {item_info.get('title', 'N/A')}")
            logger.info(f"   Item ID: {item_id}")
            logger.info(f"   Category: {item_info.get('category', 'N/A')}")
            logger.info(f"   Scores:")
            logger.info(f"     - ALS:     {row['als_score']:.4f}")
            logger.info(f"     - Content: {row['content_score']:.4f}")
            logger.info(f"     - Hybrid:  {row['hybrid_score']:.4f}")

        logger.info("\n" + "=" * 60)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

