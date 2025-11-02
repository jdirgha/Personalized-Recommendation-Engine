"""
Storage layer for API data access.

Provides simple in-memory and file-based lookups for items, users, and feedback.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.io_utils import read_parquet
from src.logging_utils import setup_logger

logger = setup_logger(__name__)


class Storage:
    """
    Storage for items, users, and feedback.

    Parameters
    ----------
    items_path : str
        Path to items parquet file.
    feedback_path : str, optional
        Path to feedback JSON file.
    """

    def __init__(self, items_path: str, feedback_path: Optional[str] = None):
        self.items_path = items_path
        self.feedback_path = feedback_path or "data/processed/feedback.json"

        # Load items
        logger.info(f"Loading items from {items_path}...")
        self.items_df = read_parquet(items_path)
        self.items_dict = self._build_items_dict(self.items_df)
        logger.info(f"Done: Loaded {len(self.items_dict)} items")

        # Load feedback (or create empty)
        self.feedback = self._load_feedback()

    def _build_items_dict(self, df: pd.DataFrame) -> Dict[str, dict]:
        """Build dictionary for fast item lookup."""
        items_dict = {}
        for _, row in df.iterrows():
            items_dict[row["item_id"]] = row.to_dict()
        return items_dict

    def _load_feedback(self) -> List[dict]:
        """Load feedback from JSON file."""
        feedback_file = Path(self.feedback_path)
        if feedback_file.exists():
            with open(feedback_file, "r") as f:
                return json.load(f)
        return []

    def _save_feedback(self) -> None:
        """Save feedback to JSON file."""
        feedback_file = Path(self.feedback_path)
        feedback_file.parent.mkdir(parents=True, exist_ok=True)

        with open(feedback_file, "w") as f:
            json.dump(self.feedback, f, indent=2)

    def get_item(self, item_id: str) -> Optional[dict]:
        """
        Get item by ID.

        Parameters
        ----------
        item_id : str
            Item identifier.

        Returns
        -------
        dict or None
            Item metadata, or None if not found.
        """
        return self.items_dict.get(item_id, None)

    def get_items(self, item_ids: List[str]) -> List[dict]:
        """
        Get multiple items by IDs.

        Parameters
        ----------
        item_ids : list
            List of item identifiers.

        Returns
        -------
        list
            List of item metadata dicts.
        """
        items = []
        for item_id in item_ids:
            item = self.get_item(item_id)
            if item is not None:
                items.append(item)
        return items

    def add_feedback(self, user_id: str, item_id: str, action: str) -> bool:
        """
        Add user feedback.

        Parameters
        ----------
        user_id : str
            User identifier.
        item_id : str
            Item identifier.
        action : str
            Action type (click, purchase, etc.).

        Returns
        -------
        bool
            True if successful.
        """
        feedback_entry = {
            "user_id": user_id,
            "item_id": item_id,
            "action": action,
            "timestamp": pd.Timestamp.now().isoformat(),
        }

        self.feedback.append(feedback_entry)
        self._save_feedback()

        logger.info(f"Recorded feedback: {feedback_entry}")

        return True

    def get_user_feedback(self, user_id: str) -> List[dict]:
        """
        Get feedback for a specific user.

        Parameters
        ----------
        user_id : str
            User identifier.

        Returns
        -------
        list
            List of feedback entries.
        """
        return [fb for fb in self.feedback if fb["user_id"] == user_id]

    def search_items(
        self,
        query: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 10,
    ) -> List[dict]:
        """
        Search items by query or category.

        Parameters
        ----------
        query : str, optional
            Text query to search in title/description.
        category : str, optional
            Category filter.
        limit : int
            Maximum number of results.

        Returns
        -------
        list
            List of matching items.
        """
        results = []

        for item_id, item in self.items_dict.items():
            # Category filter
            if category is not None:
                if item.get("category", "").lower() != category.lower():
                    continue

            # Query filter (simple substring match)
            if query is not None:
                query_lower = query.lower()
                title = item.get("title", "").lower()
                desc = item.get("description", "").lower()

                if query_lower not in title and query_lower not in desc:
                    continue

            results.append(item)

            if len(results) >= limit:
                break

        return results

