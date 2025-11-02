"""
Download and prepare Amazon Reviews dataset (optional).

Downloads a subset of Amazon product reviews for real-world testing.
"""

import argparse
import gzip
import json
import urllib.request
from pathlib import Path

import pandas as pd

from src.logging_utils import setup_logger

logger = setup_logger(__name__)


def download_file(url: str, output_path: str) -> None:
    """
    Download file from URL.

    Parameters
    ----------
    url : str
        URL to download from.
    output_path : str
        Local path to save file.
    """
    logger.info(f"Downloading from {url}...")

    urllib.request.urlretrieve(url, output_path)

    logger.info(f"Done: Downloaded to {output_path}")


def parse_amazon_reviews(
    reviews_path: str,
    metadata_path: str,
    output_dir: str,
    sample_size: int = 100000,
) -> None:
    """
    Parse Amazon reviews into interactions and items format.

    Parameters
    ----------
    reviews_path : str
        Path to reviews JSON.gz file.
    metadata_path : str
        Path to metadata JSON.gz file.
    output_dir : str
        Output directory for parsed CSVs.
    sample_size : int
        Maximum number of reviews to process.
    """
    logger.info("Parsing Amazon reviews...")

    # Parse reviews
    interactions = []
    count = 0

    with gzip.open(reviews_path, "rt", encoding="utf-8") as f:
        for line in f:
            if count >= sample_size:
                break

            review = json.loads(line)

            interactions.append({
                "user_id": review.get("reviewerID", "unknown"),
                "item_id": review.get("asin", "unknown"),
                "rating": float(review.get("overall", 3.0)),
                "timestamp": int(review.get("unixReviewTime", 0)),
            })

            count += 1

            if count % 10000 == 0:
                logger.info(f"  Processed {count} reviews...")

    interactions_df = pd.DataFrame(interactions)
    logger.info(f"Done: Parsed {len(interactions_df)} interactions")

    # Parse metadata
    items = {}

    with gzip.open(metadata_path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                item_id = item.get("asin")

                if item_id is None:
                    continue

                # Get only items that appear in interactions
                if item_id not in interactions_df["item_id"].values:
                    continue

                title = item.get("title", "Unknown")
                description = item.get("description", "")
                
                if isinstance(description, list):
                    description = " ".join(description)

                category = item.get("category", ["Unknown"])
                if isinstance(category, list) and len(category) > 0:
                    category = category[0]
                else:
                    category = "Unknown"

                items[item_id] = {
                    "item_id": item_id,
                    "title": title,
                    "description": description[:500],  # Truncate long descriptions
                    "category": category,
                }

            except json.JSONDecodeError:
                continue

    items_df = pd.DataFrame(list(items.values()))
    logger.info(f"Done: Parsed {len(items_df)} items")

    # Filter interactions to only include items with metadata
    interactions_df = interactions_df[interactions_df["item_id"].isin(items_df["item_id"])]
    logger.info(f"Filtered to {len(interactions_df)} interactions with metadata")

    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    interactions_df.to_csv(output_path / "interactions.csv", index=False)
    items_df.to_csv(output_path / "items.csv", index=False)

    logger.info(f"Done: Saved to {output_dir}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Download Amazon reviews dataset")
    parser.add_argument(
        "--category",
        default="Electronics",
        help="Product category (Electronics, Books, etc.)",
    )
    parser.add_argument(
        "--output_dir",
        default="data/raw",
        help="Output directory",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=100000,
        help="Maximum number of reviews to process",
    )

    args = parser.parse_args()

    logger.info("Amazon Reviews Dataset Downloader")
    logger.info(f"Category: {args.category}")

    # Amazon review dataset URLs (example - may need to be updated)
    # These are from Julian McAuley's dataset collection
    base_url = "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
    
    reviews_url = f"{base_url}reviews_{args.category}_5.json.gz"
    metadata_url = f"{base_url}meta_{args.category}.json.gz"

    # Download paths
    download_dir = Path("data/amazon_raw")
    download_dir.mkdir(parents=True, exist_ok=True)

    reviews_path = download_dir / f"reviews_{args.category}.json.gz"
    metadata_path = download_dir / f"meta_{args.category}.json.gz"

    # Download files
    logger.info("Note: This will download large files (~hundreds of MB)")
    logger.info("Press Ctrl+C to cancel if you don't want to proceed.")

    try:
        if not reviews_path.exists():
            download_file(reviews_url, str(reviews_path))
        else:
            logger.info(f"Reviews file already exists: {reviews_path}")

        if not metadata_path.exists():
            download_file(metadata_url, str(metadata_path))
        else:
            logger.info(f"Metadata file already exists: {metadata_path}")

        # Parse and save
        parse_amazon_reviews(
            str(reviews_path),
            str(metadata_path),
            args.output_dir,
            args.sample_size,
        )

        logger.info("\nDone: Amazon reviews dataset ready!")
        logger.info(f"Files saved to {args.output_dir}")

    except urllib.error.HTTPError as e:
        logger.error(f"Failed to download: {e}")
        logger.error("The dataset URLs may have changed. Please check:")
        logger.error("https://cseweb.ucsd.edu/~jmcauley/datasets.html#amazon_reviews")
        logger.info("\nAlternative: Use the synthetic dataset instead (make data-synth)")

    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

