"""
Generate synthetic interaction and item datasets.

Creates realistic synthetic data for immediate testing without external dependencies.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.logging_utils import setup_logger

logger = setup_logger(__name__)


def generate_items(n_items: int, categories: list) -> pd.DataFrame:
    """
    Generate synthetic item metadata.

    Parameters
    ----------
    n_items : int
        Number of items to generate.
    categories : list
        List of category names.

    Returns
    -------
    pd.DataFrame
        Items with columns: item_id, title, description, category.
    """
    logger.info(f"Generating {n_items} items...")

    items = []

    adjectives = [
        "Premium", "Professional", "Advanced", "Essential", "Deluxe",
        "Classic", "Modern", "Vintage", "Innovative", "Smart",
        "Portable", "Wireless", "Ultra", "Pro", "Max"
    ]

    product_types = {
        "Electronics": ["Headphones", "Speaker", "Camera", "Monitor", "Keyboard", "Mouse", "Tablet"],
        "Books": ["Novel", "Guide", "Handbook", "Encyclopedia", "Textbook", "Cookbook"],
        "Clothing": ["Shirt", "Jacket", "Pants", "Dress", "Sweater", "Shoes"],
        "Home": ["Lamp", "Chair", "Table", "Rug", "Pillow", "Blanket"],
        "Sports": ["Ball", "Racket", "Mat", "Weights", "Bike", "Shoes"],
        "Toys": ["Puzzle", "Game", "Doll", "Car", "Building Set"],
        "Food": ["Snack", "Beverage", "Supplement", "Protein Bar", "Tea"],
        "Health": ["Vitamin", "Supplement", "First Aid Kit", "Thermometer"],
    }

    for i in range(n_items):
        item_id = f"item_{i}"
        category = random.choice(categories)

        # Generate title
        adj = random.choice(adjectives)
        product_type = random.choice(product_types.get(category, ["Product"]))
        title = f"{adj} {product_type}"

        # Generate description
        features = [
            "high quality", "durable", "eco-friendly", "easy to use",
            "ergonomic design", "sleek appearance", "great value",
            "customer favorite", "top rated", "best seller"
        ]
        desc_features = random.sample(features, k=min(3, len(features)))
        description = f"{title} - {', '.join(desc_features)}. Perfect for everyday use."

        items.append({
            "item_id": item_id,
            "title": title,
            "description": description,
            "category": category,
        })

    items_df = pd.DataFrame(items)
    logger.info(f"Done: Generated {len(items_df)} items")

    return items_df


def generate_interactions(
    n_users: int,
    n_items: int,
    n_interactions: int,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic user-item interactions with realistic patterns.

    Parameters
    ----------
    n_users : int
        Number of users.
    n_items : int
        Number of items.
    n_interactions : int
        Number of interactions to generate.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Interactions with columns: user_id, item_id, rating, timestamp.
    """
    logger.info(f"Generating {n_interactions} interactions for {n_users} users and {n_items} items...")

    np.random.seed(seed)
    random.seed(seed)

    # Create item popularity (power-law distribution)
    item_popularity = np.random.zipf(1.5, n_items)
    item_popularity = item_popularity / item_popularity.sum()

    # Create user activity levels (some users more active)
    user_activity = np.random.zipf(1.3, n_users)
    user_activity = user_activity / user_activity.sum()

    interactions = []

    # Assign interactions to users based on activity
    user_interaction_counts = np.random.multinomial(
        n_interactions,
        user_activity
    )

    # Timestamp range (last 365 days)
    current_time = 1700000000  # Unix timestamp
    time_range = 365 * 24 * 3600

    for user_idx, n_user_interactions in enumerate(user_interaction_counts):
        if n_user_interactions == 0:
            continue

        user_id = f"user_{user_idx}"

        # User has preferences (likes certain items more)
        user_item_prefs = item_popularity.copy()
        
        # Add randomness to user preferences
        noise = np.random.dirichlet(np.ones(n_items) * 0.1)
        user_item_prefs = 0.7 * user_item_prefs + 0.3 * noise
        user_item_prefs = user_item_prefs / user_item_prefs.sum()

        # Sample items for this user
        sampled_items = np.random.choice(
            n_items,
            size=min(n_user_interactions, n_items),
            replace=False,
            p=user_item_prefs
        )

        # Generate interactions
        for item_idx in sampled_items:
            item_id = f"item_{item_idx}"

            # Rating (implicit: mostly 1.0, or explicit: 1-5)
            # For implicit feedback, use 1.0
            rating = 1.0

            # Timestamp (spread over time range)
            timestamp = current_time - random.randint(0, time_range)

            interactions.append({
                "user_id": user_id,
                "item_id": item_id,
                "rating": rating,
                "timestamp": timestamp,
            })

    interactions_df = pd.DataFrame(interactions)

    # Sort by timestamp
    interactions_df = interactions_df.sort_values("timestamp").reset_index(drop=True)

    logger.info(f"Done: Generated {len(interactions_df)} interactions")
    logger.info(f"  Users: {interactions_df['user_id'].nunique()}")
    logger.info(f"  Items: {interactions_df['item_id'].nunique()}")

    return interactions_df


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Generate synthetic dataset")
    parser.add_argument("--config", default="conf/config.yaml", help="Config file path")
    parser.add_argument("--n_users", type=int, help="Number of users (overrides config)")
    parser.add_argument("--n_items", type=int, help="Number of items (overrides config)")
    parser.add_argument("--n_interactions", type=int, help="Number of interactions (overrides config)")
    parser.add_argument("--seed", type=int, help="Random seed (overrides config)")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Override with CLI args if provided
    n_users = args.n_users or config.data.synthetic.n_users
    n_items = args.n_items or config.data.synthetic.n_items
    n_interactions = args.n_interactions or config.data.synthetic.n_interactions
    seed = args.seed or config.seed

    logger.info("Synthetic Data Generation")
    logger.info(f"Users: {n_users}, Items: {n_items}, Interactions: {n_interactions}")

    # Create output directory
    raw_dir = Path(config.paths.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Generate items
    items_df = generate_items(n_items, config.data.synthetic.categories)

    # Generate interactions
    interactions_df = generate_interactions(n_users, n_items, n_interactions, seed)

    # Save to CSV
    items_path = raw_dir / "items.csv"
    interactions_path = raw_dir / "interactions.csv"

    items_df.to_csv(items_path, index=False)
    interactions_df.to_csv(interactions_path, index=False)

    logger.info(f"Done: Saved items to {items_path}")
    logger.info(f"Done: Saved interactions to {interactions_path}")

    # Print statistics
    logger.info("\nDataset Statistics:")
    logger.info(f"  Items: {len(items_df)}")
    logger.info(f"  Users: {interactions_df['user_id'].nunique()}")
    logger.info(f"  Interactions: {len(interactions_df)}")
    logger.info(f"  Sparsity: {1 - len(interactions_df) / (n_users * n_items):.4f}")

    logger.info("\nDone: Synthetic data generation complete!")


if __name__ == "__main__":
    main()

