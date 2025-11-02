"""
Offline evaluation utilities for recommendation models.

Evaluates ALS, content-based, and hybrid strategies on validation/test sets.
"""

from typing import Dict, List, Set

import pandas as pd

from src.evaluation.metrics import evaluate_recommendations
from src.logging_utils import setup_logger

logger = setup_logger(__name__)


class OfflineEvaluator:
    """
    Evaluator for offline recommendation metrics.

    Parameters
    ----------
    interactions_df : pd.DataFrame
        Ground truth interactions with columns: user_id, item_id.
    ks : list of int
        K values for metrics.
    """

    def __init__(self, interactions_df: pd.DataFrame, ks: List[int]):
        self.interactions_df = interactions_df
        self.ks = ks

        # Build ground truth map
        self.ground_truth = self._build_ground_truth(interactions_df)

    def _build_ground_truth(self, df: pd.DataFrame) -> Dict[str, Set[str]]:
        """
        Build ground truth mapping from user to relevant items.

        Parameters
        ----------
        df : pd.DataFrame
            Interactions DataFrame.

        Returns
        -------
        dict
            Mapping from user_id to set of relevant item_ids.
        """
        gt = {}
        for user_id, group in df.groupby("user_id"):
            gt[user_id] = set(group["item_id"].values)
        return gt

    def evaluate(
        self,
        recommendations_df: pd.DataFrame,
        strategy_name: str = "model",
    ) -> Dict[int, Dict[str, float]]:
        """
        Evaluate recommendations against ground truth.

        Parameters
        ----------
        recommendations_df : pd.DataFrame
            Recommendations with columns: user_id, item_id (ordered by rank).
        strategy_name : str
            Name of the strategy (for logging).

        Returns
        -------
        dict
            Metrics for each K value.
        """
        logger.info(f"Evaluating {strategy_name}...")

        # Build recommendations per user
        user_recs = []
        user_gts = []

        for user_id, group in recommendations_df.groupby("user_id"):
            if user_id not in self.ground_truth:
                continue

            recs = group["item_id"].tolist()
            gt = self.ground_truth[user_id]

            user_recs.append(recs)
            user_gts.append(gt)

        # Compute metrics
        if len(user_recs) == 0:
            logger.warning(f"No valid users for evaluation of {strategy_name}")
            return {k: {"recall": 0.0, "map": 0.0, "ndcg": 0.0} for k in self.ks}

        metrics = evaluate_recommendations(user_recs, user_gts, self.ks)

        # Log results
        for k, values in metrics.items():
            logger.info(
                f"{strategy_name} @ K={k}: "
                f"Recall={values['recall']:.4f}, "
                f"MAP={values['map']:.4f}, "
                f"NDCG={values['ndcg']:.4f}"
            )

        return metrics

    def compare_strategies(
        self,
        strategies_dict: Dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Compare multiple strategies.

        Parameters
        ----------
        strategies_dict : dict
            Mapping from strategy name to recommendations DataFrame.

        Returns
        -------
        pd.DataFrame
            Comparison table with columns: strategy, k, recall, map, ndcg.
        """
        logger.info(f"Comparing {len(strategies_dict)} strategies...")

        rows = []

        for strategy_name, recs_df in strategies_dict.items():
            metrics = self.evaluate(recs_df, strategy_name)

            for k, values in metrics.items():
                rows.append({
                    "strategy": strategy_name,
                    "k": k,
                    "recall": values["recall"],
                    "map": values["map"],
                    "ndcg": values["ndcg"],
                })

        comparison_df = pd.DataFrame(rows)

        return comparison_df

    def generate_report(
        self,
        comparison_df: pd.DataFrame,
        output_path: str,
    ) -> None:
        """
        Generate markdown report with comparison results.

        Parameters
        ----------
        comparison_df : pd.DataFrame
            Comparison table.
        output_path : str
            Path to save markdown report.
        """
        logger.info(f"Generating report: {output_path}")

        with open(output_path, "w") as f:
            f.write("# Recommendation Model Evaluation Report\n\n")

            # Overall best
            best_row = comparison_df.loc[comparison_df["ndcg"].idxmax()]
            f.write(f"**Best Model**: {best_row['strategy']} @ K={best_row['k']} "
                   f"(NDCG={best_row['ndcg']:.4f})\n\n")

            # Table per K
            for k in sorted(comparison_df["k"].unique()):
                f.write(f"## Metrics @ K={k}\n\n")
                k_df = comparison_df[comparison_df["k"] == k].copy()

                # Format as markdown table
                f.write("| Strategy | Recall@{} | MAP@{} | NDCG@{} |\n".format(k, k, k))
                f.write("|----------|-----------|--------|--------|\n")

                for _, row in k_df.iterrows():
                    f.write(
                        f"| {row['strategy']} | {row['recall']:.4f} | "
                        f"{row['map']:.4f} | {row['ndcg']:.4f} |\n"
                    )

                f.write("\n")

                # Highlight best per metric
                best_recall = k_df.loc[k_df["recall"].idxmax(), "strategy"]
                best_map = k_df.loc[k_df["map"].idxmax(), "strategy"]
                best_ndcg = k_df.loc[k_df["ndcg"].idxmax(), "strategy"]

                f.write(f"**Best Recall**: {best_recall}  \n")
                f.write(f"**Best MAP**: {best_map}  \n")
                f.write(f"**Best NDCG**: {best_ndcg}  \n\n")

            # Summary insights
            f.write("## Summary\n\n")

            # Count wins per strategy
            wins = {}
            for k in comparison_df["k"].unique():
                k_df = comparison_df[comparison_df["k"] == k]
                for metric in ["recall", "map", "ndcg"]:
                    best_strategy = k_df.loc[k_df[metric].idxmax(), "strategy"]
                    wins[best_strategy] = wins.get(best_strategy, 0) + 1

            f.write("**Strategy Wins (across all metrics and K values)**:\n\n")
            for strategy, count in sorted(wins.items(), key=lambda x: x[1], reverse=True):
                f.write(f"- {strategy}: {count} wins\n")

            f.write("\n")
            f.write("---\n\n")
            f.write("*Generated by RecSys-BERT-ALS evaluation pipeline*\n")

        logger.info(f"Done: Report saved to {output_path}")

