"""
Service layer for recommendation logic.

Orchestrates model inference and caching for API endpoints.
"""

from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

from src.config import Config, load_config
from src.io_utils import load_npz, read_csv, read_parquet
from src.logging_utils import setup_logger
from src.models.als_trainer import ALSTrainer
from src.models.bert_embedder import BERTEmbedder
from src.models.hybrid_ranker import HybridRanker

logger = setup_logger(__name__)


class RecommendationService:
    """
    Service for generating recommendations.

    Loads models and provides methods for ALS, content, and hybrid recommendations.

    Parameters
    ----------
    config : Config
        Configuration object.
    """

    def __init__(self, config: Config):
        self.config = config

        # Initialize Spark (lazy, only if needed)
        self._spark: Optional[SparkSession] = None

        # Load models and data
        logger.info("Loading models and data...")
        self._load_data()
        self._load_models()
        logger.info("Done: Service initialized!")

    @property
    def spark(self) -> SparkSession:
        """Lazy Spark session initialization."""
        if self._spark is None:
            self._spark = (
                SparkSession.builder
                .master(self.config.spark.master)
                .appName(self.config.spark.app_name)
                .config("spark.driver.memory", self.config.spark.driver_memory)
                .getOrCreate()
            )
            self._spark.sparkContext.setLogLevel(self.config.spark.log_level)
        return self._spark

    def _load_data(self) -> None:
        """Load ID mappings and interactions."""
        # Load ID mappings
        logger.info("Loading ID mappings...")
        user2idx_df = read_csv(self.config.paths.user2idx)
        item2idx_df = read_csv(self.config.paths.item2idx)

        self.user2idx = dict(zip(user2idx_df["user_id"], user2idx_df["user_idx"]))
        self.item2idx = dict(zip(item2idx_df["item_id"], item2idx_df["item_idx"]))
        self.idx2user = {v: k for k, v in self.user2idx.items()}
        self.idx2item = {v: k for k, v in self.item2idx.items()}

        logger.info(f"Loaded {len(self.user2idx)} users, {len(self.item2idx)} items")

        # Load training interactions (for exclusion)
        logger.info("Loading training interactions...")
        self.train_interactions = read_parquet(self.config.paths.interactions_train)
        self.user_history = self._build_user_history(self.train_interactions)

    def _build_user_history(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """Build map of user to interacted items."""
        history = {}
        for user_id, group in df.groupby("user_id"):
            history[user_id] = group["item_id"].tolist()
        return history

    def _load_models(self) -> None:
        """Load ALS model and BERT embeddings."""
        # Load ALS
        logger.info("Loading ALS model...")
        self.als_trainer = ALSTrainer(self.config.als, self.spark)
        self.als_trainer.load(self.config.paths.als_model)

        # Load BERT embeddings
        logger.info("Loading BERT embeddings...")
        item_emb_data = load_npz(self.config.paths.item_embeddings)
        self.item_ids = item_emb_data["item_ids"]
        self.item_embeddings_matrix = item_emb_data["embeddings"]
        self.item_embeddings = {
            item_id: self.item_embeddings_matrix[i]
            for i, item_id in enumerate(self.item_ids)
        }

        user_emb_data = load_npz(self.config.paths.user_embeddings)
        self.user_ids = user_emb_data["user_ids"]
        self.user_profiles_matrix = user_emb_data["embeddings"]
        self.user_profiles = {
            user_id: self.user_profiles_matrix[i]
            for i, user_id in enumerate(self.user_ids)
        }

        # Initialize BERT embedder (for similarity computation)
        logger.info("Initializing BERT embedder...")
        self.bert_embedder = BERTEmbedder(self.config.bert)

        # Initialize hybrid ranker
        logger.info("Initializing hybrid ranker...")
        self.hybrid_ranker = HybridRanker(
            config=self.config.hybrid,
            als_trainer=self.als_trainer,
            bert_embedder=self.bert_embedder,
            item_embeddings=self.item_embeddings,
            user_profiles=self.user_profiles,
            user2idx=self.user2idx,
            item2idx=self.item2idx,
            idx2item=self.idx2item,
        )

    @lru_cache(maxsize=1000)
    def get_recommendations(
        self,
        user_id: str,
        k: int = 20,
        strategy: str = "hybrid",
        alpha: Optional[float] = None,
        exclude_seen: bool = True,
    ) -> pd.DataFrame:
        """
        Get recommendations for a user.

        Parameters
        ----------
        user_id : str
            User identifier.
        k : int
            Number of recommendations.
        strategy : str
            Recommendation strategy ('als', 'content', or 'hybrid').
        alpha : float, optional
            Blending weight for hybrid. If None, uses config value.
        exclude_seen : bool
            Whether to exclude already-seen items.

        Returns
        -------
        pd.DataFrame
            Recommendations with scores.
        """
        # Get exclusion list
        exclude_items = None
        if exclude_seen:
            exclude_items = self.user_history.get(user_id, [])

        # Generate recommendations based on strategy
        if strategy == "hybrid":
            recs = self.hybrid_ranker.recommend(
                user_id, k, exclude_items=exclude_items, alpha=alpha
            )

        elif strategy == "als":
            # Force ALS-only by setting alpha=1.0
            recs = self.hybrid_ranker.recommend(
                user_id, k, exclude_items=exclude_items, alpha=1.0
            )

        elif strategy == "content":
            # Force content-only by setting alpha=0.0
            recs = self.hybrid_ranker.recommend(
                user_id, k, exclude_items=exclude_items, alpha=0.0
            )

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        return recs

    def clear_cache(self) -> None:
        """Clear recommendation cache."""
        self.get_recommendations.cache_clear()
        logger.info("Cache cleared")


# Global service instance (lazy initialization)
_service_instance: Optional[RecommendationService] = None


def get_service(config_path: str = "conf/config.yaml") -> RecommendationService:
    """
    Get or create the global service instance.

    Parameters
    ----------
    config_path : str
        Path to configuration file.

    Returns
    -------
    RecommendationService
        The service instance.
    """
    global _service_instance

    if _service_instance is None:
        config = load_config(config_path)
        _service_instance = RecommendationService(config)

    return _service_instance

