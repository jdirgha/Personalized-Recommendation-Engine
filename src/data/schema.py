"""
Data schemas and validation using dataclasses.

Defines the structure for interactions and items datasets.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Interaction:
    """
    Schema for user-item interaction.

    Attributes
    ----------
    user_id : str
        User identifier.
    item_id : str
        Item identifier.
    rating : float
        Rating value (explicit) or implicit signal (e.g., 1.0 for click).
    timestamp : int
        Unix timestamp of interaction.
    """

    user_id: str
    item_id: str
    rating: float
    timestamp: int


@dataclass
class Item:
    """
    Schema for item metadata.

    Attributes
    ----------
    item_id : str
        Item identifier.
    title : str
        Item title.
    description : str
        Item description/content.
    category : str, optional
        Item category.
    """

    item_id: str
    title: str
    description: str
    category: Optional[str] = None


@dataclass
class User:
    """
    Schema for user metadata (optional, for future extensions).

    Attributes
    ----------
    user_id : str
        User identifier.
    metadata : dict, optional
        Additional user metadata.
    """

    user_id: str
    metadata: Optional[dict] = None


# Spark schema definitions
INTERACTIONS_SPARK_SCHEMA = """
    user_id STRING,
    item_id STRING,
    rating DOUBLE,
    timestamp LONG
"""

ITEMS_SPARK_SCHEMA = """
    item_id STRING,
    title STRING,
    description STRING,
    category STRING
"""

