"""
ALS (Alternating Least Squares) trainer using PySpark.

Handles both explicit and implicit feedback collaborative filtering.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.config import ALSConfig
from src.logging_utils import setup_logger

logger = setup_logger(__name__)


class ALSTrainer:
    """
    Trainer for ALS collaborative filtering model.

    Parameters
    ----------
    config : ALSConfig
        ALS configuration.
    spark : SparkSession
        Spark session.

    Attributes
    ----------
    model : ALSModel or None
        Trained ALS model.
    user_factors : pd.DataFrame or None
        User factor matrix.
    item_factors : pd.DataFrame or None
        Item factor matrix.
    """

    def __init__(self, config: ALSConfig, spark: SparkSession):
        self.config = config
        self.spark = spark
        self.model: Optional[ALSModel] = None
        self.user_factors: Optional[pd.DataFrame] = None
        self.item_factors: Optional[pd.DataFrame] = None

    def train(self, train_df: DataFrame, val_df: Optional[DataFrame] = None) -> ALSModel:
        """
        Train ALS model.

        Parameters
        ----------
        train_df : DataFrame
            Training interactions with columns: user_idx, item_idx, rating.
        val_df : DataFrame, optional
            Validation interactions for monitoring.

        Returns
        -------
        ALSModel
            Trained model.
        """
        logger.info("Training ALS model...")
        logger.info(f"Config: rank={self.config.rank}, reg={self.config.reg_param}, "
                   f"implicit={self.config.implicit}, alpha={self.config.alpha_implicit}")

        # Convert ratings to confidence for implicit feedback
        if self.config.implicit:
            train_df = train_df.withColumn(
                "confidence",
                1.0 + self.config.alpha_implicit * F.col("rating")
            )
            rating_col = "confidence"
        else:
            rating_col = "rating"

        # Initialize ALS
        als = ALS(
            rank=self.config.rank,
            maxIter=self.config.max_iter,
            regParam=self.config.reg_param,
            userCol="user_idx",
            itemCol="item_idx",
            ratingCol=rating_col,
            nonnegative=self.config.nonnegative,
            implicitPrefs=self.config.implicit,
            coldStartStrategy=self.config.cold_start_strategy,
        )

        # Train
        self.model = als.fit(train_df)
        logger.info("Done: ALS training complete!")

        # Extract factors
        self._extract_factors()

        # Evaluate on validation if provided
        if val_df is not None:
            self._evaluate_on_val(val_df)

        return self.model

    def _extract_factors(self) -> None:
        """Extract user and item factor matrices from trained model."""
        if self.model is None:
            raise ValueError("Model not trained yet")

        logger.info("Extracting user and item factors...")

        # Get factors as Spark DataFrames
        user_factors_spark = self.model.userFactors
        item_factors_spark = self.model.itemFactors

        # Convert to pandas for easier manipulation
        self.user_factors = user_factors_spark.toPandas()
        self.item_factors = item_factors_spark.toPandas()

        logger.info(f"User factors shape: {self.user_factors.shape}")
        logger.info(f"Item factors shape: {self.item_factors.shape}")

    def _evaluate_on_val(self, val_df: DataFrame) -> None:
        """
        Evaluate model on validation set.

        Parameters
        ----------
        val_df : DataFrame
            Validation interactions.
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        logger.info("Evaluating on validation set...")

        # Make predictions
        predictions = self.model.transform(val_df)

        # Compute RMSE (for explicit) or other metrics
        if not self.config.implicit:
            mse = predictions.filter(F.col("prediction").isNotNull()).select(
                F.mean((F.col("rating") - F.col("prediction")) ** 2)
            ).collect()[0][0]

            rmse = np.sqrt(mse)
            logger.info(f"Validation RMSE: {rmse:.4f}")
        else:
            # For implicit, log basic stats
            null_count = predictions.filter(F.col("prediction").isNull()).count()
            total_count = predictions.count()
            logger.info(f"Validation predictions: {total_count - null_count}/{total_count} non-null")

    def score_user_items(
        self,
        user_idx: int,
        item_indices: np.ndarray,
    ) -> np.ndarray:
        """
        Score items for a user using dot product of factors.

        Parameters
        ----------
        user_idx : int
            User index.
        item_indices : np.ndarray
            Array of item indices.

        Returns
        -------
        np.ndarray
            Scores for each item.
        """
        if self.user_factors is None or self.item_factors is None:
            raise ValueError("Factors not extracted. Train model first.")

        # Get user factor
        user_row = self.user_factors[self.user_factors["id"] == user_idx]
        if len(user_row) == 0:
            # Cold start: return zeros
            return np.zeros(len(item_indices))

        user_vec = np.array(user_row.iloc[0]["features"])

        # Get item factors
        item_rows = self.item_factors[self.item_factors["id"].isin(item_indices)]
        
        # Create a mapping for fast lookup
        item_idx_to_row = {row["id"]: row["features"] for _, row in item_rows.iterrows()}

        # Compute scores
        scores = []
        for item_idx in item_indices:
            if item_idx in item_idx_to_row:
                item_vec = np.array(item_idx_to_row[item_idx])
                score = np.dot(user_vec, item_vec)
            else:
                # Cold start item
                score = 0.0
            scores.append(score)

        return np.array(scores)

    def get_top_k_for_user(
        self,
        user_idx: int,
        k: int,
        exclude_items: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get top-K items for a user.

        Parameters
        ----------
        user_idx : int
            User index.
        k : int
            Number of items to return.
        exclude_items : np.ndarray, optional
            Item indices to exclude (e.g., already interacted).

        Returns
        -------
        item_indices : np.ndarray
            Top-K item indices.
        scores : np.ndarray
            Corresponding scores.
        """
        if self.item_factors is None:
            raise ValueError("Factors not extracted. Train model first.")

        # Get all item indices
        all_item_indices = self.item_factors["id"].values

        # Exclude items if specified
        if exclude_items is not None:
            mask = ~np.isin(all_item_indices, exclude_items)
            candidate_indices = all_item_indices[mask]
        else:
            candidate_indices = all_item_indices

        # Score all candidates
        scores = self.score_user_items(user_idx, candidate_indices)

        # Get top-K
        top_k_idx = np.argsort(scores)[::-1][:k]
        top_items = candidate_indices[top_k_idx]
        top_scores = scores[top_k_idx]

        return top_items, top_scores

    def save(self, path: str) -> None:
        """
        Save ALS model to disk.

        Parameters
        ----------
        path : str
            Output directory path.
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        model_path = Path(path)
        model_path.mkdir(parents=True, exist_ok=True)

        # Save Spark model
        spark_model_path = str(model_path / "spark_model")
        self.model.write().overwrite().save(spark_model_path)
        logger.info(f"Saved ALS model to {spark_model_path}")

        # Save factors as parquet for fast loading
        if self.user_factors is not None:
            user_factors_path = str(model_path / "user_factors.parquet")
            self.user_factors.to_parquet(user_factors_path)
            logger.info(f"Saved user factors to {user_factors_path}")

        if self.item_factors is not None:
            item_factors_path = str(model_path / "item_factors.parquet")
            self.item_factors.to_parquet(item_factors_path)
            logger.info(f"Saved item factors to {item_factors_path}")

    def load(self, path: str) -> None:
        """
        Load ALS model from disk.

        Parameters
        ----------
        path : str
            Model directory path.
        """
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model path not found: {path}")

        # Load Spark model
        spark_model_path = str(model_path / "spark_model")
        self.model = ALSModel.load(spark_model_path)
        logger.info(f"Loaded ALS model from {spark_model_path}")

        # Load factors
        user_factors_path = model_path / "user_factors.parquet"
        item_factors_path = model_path / "item_factors.parquet"

        if user_factors_path.exists():
            self.user_factors = pd.read_parquet(user_factors_path)
            logger.info(f"Loaded user factors: {self.user_factors.shape}")

        if item_factors_path.exists():
            self.item_factors = pd.read_parquet(item_factors_path)
            logger.info(f"Loaded item factors: {self.item_factors.shape}")

