"""
Generate BERT embeddings for items and user profiles.

Creates semantic embeddings using HuggingFace Transformers.
"""

import argparse

import torch

from src.config import load_config
from src.io_utils import read_parquet, save_npz
from src.logging_utils import setup_logger
from src.models.bert_embedder import BERTEmbedder

logger = setup_logger(__name__)


def main():
    """Main BERT embedding pipeline."""
    parser = argparse.ArgumentParser(description="Generate BERT embeddings")
    parser.add_argument("--config", default="conf/config.yaml", help="Config file path")
    parser.add_argument("--device", default=None, help="Device (cpu or cuda)")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    logger.info("=" * 60)
    logger.info("BERT Embedding Generation")
    logger.info("=" * 60)

    # Set device
    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"Using device: {device}")

    # Initialize embedder
    logger.info("Initializing BERT embedder...")
    embedder = BERTEmbedder(config.bert, device=device)

    # Load items
    logger.info(f"\nLoading items from {config.paths.items_processed}...")
    items_df = read_parquet(config.paths.items_processed)
    logger.info(f"Loaded {len(items_df)} items")

    # Generate item embeddings
    logger.info("\nGenerating item embeddings...")
    item_ids, item_embeddings = embedder.embed_items(items_df)

    # Save item embeddings
    logger.info(f"Saving item embeddings to {config.paths.item_embeddings}...")
    save_npz(
        config.paths.item_embeddings,
        item_ids=item_ids,
        embeddings=item_embeddings,
    )
    logger.info(f"Done: Saved item embeddings: {item_embeddings.shape}")

    # Load training interactions
    logger.info(f"\nLoading training interactions from {config.paths.interactions_train}...")
    train_df = read_parquet(config.paths.interactions_train)
    logger.info(f"Loaded {len(train_df)} interactions")

    # Create item embeddings dict for lookup
    item_embeddings_dict = {
        item_id: item_embeddings[i] for i, item_id in enumerate(item_ids)
    }

    # Generate user profile embeddings
    logger.info("\nGenerating user profile embeddings...")
    user_ids, user_profiles = embedder.create_user_profiles(
        train_df,
        item_embeddings_dict,
        use_recency_decay=config.bert.user_profile.use_recency_decay,
        recency_lambda=config.bert.user_profile.recency_lambda,
    )

    # Save user profiles
    logger.info(f"Saving user profiles to {config.paths.user_embeddings}...")
    save_npz(
        config.paths.user_embeddings,
        user_ids=user_ids,
        embeddings=user_profiles,
    )
    logger.info(f"Done: Saved user profiles: {user_profiles.shape}")

    logger.info("\n" + "=" * 60)
    logger.info("Done: BERT embedding generation complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

