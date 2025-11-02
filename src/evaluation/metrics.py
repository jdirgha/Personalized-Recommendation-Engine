"""
Ranking metrics for recommendation evaluation.

Implements Precision, Recall, MAP, and NDCG at K.
"""

from typing import List, Set

import numpy as np


def precision_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
    """
    Compute Precision@K.

    Parameters
    ----------
    recommended : list
        Recommended items (ordered).
    relevant : set
        Set of relevant (ground truth) items.
    k : int
        Cutoff position.

    Returns
    -------
    float
        Precision@K.
    """
    if k <= 0 or len(relevant) == 0:
        return 0.0

    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & relevant)

    return hits / k


def recall_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
    """
    Compute Recall@K.

    Parameters
    ----------
    recommended : list
        Recommended items (ordered).
    relevant : set
        Set of relevant (ground truth) items.
    k : int
        Cutoff position.

    Returns
    -------
    float
        Recall@K.
    """
    if k <= 0 or len(relevant) == 0:
        return 0.0

    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & relevant)

    return hits / len(relevant)


def average_precision_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
    """
    Compute Average Precision@K.

    Parameters
    ----------
    recommended : list
        Recommended items (ordered).
    relevant : set
        Set of relevant (ground truth) items.
    k : int
        Cutoff position.

    Returns
    -------
    float
        Average Precision@K.
    """
    if k <= 0 or len(relevant) == 0:
        return 0.0

    recommended_k = recommended[:k]

    num_hits = 0.0
    sum_precisions = 0.0

    for i, item in enumerate(recommended_k):
        if item in relevant:
            num_hits += 1.0
            precision_at_i = num_hits / (i + 1.0)
            sum_precisions += precision_at_i

    if num_hits == 0:
        return 0.0

    return sum_precisions / min(len(relevant), k)


def dcg_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
    """
    Compute Discounted Cumulative Gain@K.

    Assumes binary relevance (1 if relevant, 0 otherwise).

    Parameters
    ----------
    recommended : list
        Recommended items (ordered).
    relevant : set
        Set of relevant (ground truth) items.
    k : int
        Cutoff position.

    Returns
    -------
    float
        DCG@K.
    """
    if k <= 0:
        return 0.0

    recommended_k = recommended[:k]

    dcg = 0.0
    for i, item in enumerate(recommended_k):
        if item in relevant:
            # Binary relevance: rel = 1
            # DCG formula: sum(rel_i / log2(i + 2))
            dcg += 1.0 / np.log2(i + 2)

    return dcg


def ndcg_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
    """
    Compute Normalized Discounted Cumulative Gain@K.

    Parameters
    ----------
    recommended : list
        Recommended items (ordered).
    relevant : set
        Set of relevant (ground truth) items.
    k : int
        Cutoff position.

    Returns
    -------
    float
        NDCG@K.
    """
    if k <= 0 or len(relevant) == 0:
        return 0.0

    dcg = dcg_at_k(recommended, relevant, k)

    # Ideal DCG: place all relevant items at the top
    ideal_recommended = list(relevant)[:k]
    idcg = dcg_at_k(ideal_recommended, relevant, k)

    if idcg == 0.0:
        return 0.0

    return dcg / idcg


def mean_average_precision_at_k(
    recommendations: List[List[str]],
    ground_truths: List[Set[str]],
    k: int,
) -> float:
    """
    Compute Mean Average Precision@K (MAP@K).

    Parameters
    ----------
    recommendations : list of list
        Recommended items for each user.
    ground_truths : list of set
        Relevant items for each user.
    k : int
        Cutoff position.

    Returns
    -------
    float
        MAP@K.
    """
    if len(recommendations) != len(ground_truths):
        raise ValueError("Recommendations and ground truths must have same length")

    aps = []
    for rec, gt in zip(recommendations, ground_truths):
        ap = average_precision_at_k(rec, gt, k)
        aps.append(ap)

    return np.mean(aps) if len(aps) > 0 else 0.0


def mean_recall_at_k(
    recommendations: List[List[str]],
    ground_truths: List[Set[str]],
    k: int,
) -> float:
    """
    Compute Mean Recall@K.

    Parameters
    ----------
    recommendations : list of list
        Recommended items for each user.
    ground_truths : list of set
        Relevant items for each user.
    k : int
        Cutoff position.

    Returns
    -------
    float
        Mean Recall@K.
    """
    if len(recommendations) != len(ground_truths):
        raise ValueError("Recommendations and ground truths must have same length")

    recalls = []
    for rec, gt in zip(recommendations, ground_truths):
        recall = recall_at_k(rec, gt, k)
        recalls.append(recall)

    return np.mean(recalls) if len(recalls) > 0 else 0.0


def mean_ndcg_at_k(
    recommendations: List[List[str]],
    ground_truths: List[Set[str]],
    k: int,
) -> float:
    """
    Compute Mean NDCG@K.

    Parameters
    ----------
    recommendations : list of list
        Recommended items for each user.
    ground_truths : list of set
        Relevant items for each user.
    k : int
        Cutoff position.

    Returns
    -------
    float
        Mean NDCG@K.
    """
    if len(recommendations) != len(ground_truths):
        raise ValueError("Recommendations and ground truths must have same length")

    ndcgs = []
    for rec, gt in zip(recommendations, ground_truths):
        ndcg = ndcg_at_k(rec, gt, k)
        ndcgs.append(ndcg)

    return np.mean(ndcgs) if len(ndcgs) > 0 else 0.0


def evaluate_recommendations(
    recommendations: List[List[str]],
    ground_truths: List[Set[str]],
    ks: List[int],
) -> dict:
    """
    Evaluate recommendations across multiple K values.

    Parameters
    ----------
    recommendations : list of list
        Recommended items for each user.
    ground_truths : list of set
        Relevant items for each user.
    ks : list of int
        List of K values to evaluate.

    Returns
    -------
    dict
        Dictionary with metrics for each K.
        Format: {k: {"recall": ..., "map": ..., "ndcg": ...}}
    """
    results = {}

    for k in ks:
        recall = mean_recall_at_k(recommendations, ground_truths, k)
        map_score = mean_average_precision_at_k(recommendations, ground_truths, k)
        ndcg = mean_ndcg_at_k(recommendations, ground_truths, k)

        results[k] = {
            "recall": recall,
            "map": map_score,
            "ndcg": ndcg,
        }

    return results

