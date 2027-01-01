
"""Metrics for evaluating ranked search results."""

import math


def precision_at_k(ranked_doc_ids, relevant_doc_ids, k=10):
    """Proportion of relevant documents among the first k results."""
    if k <= 0:
        raise ValueError("k doit être supérieur à zéro.")

    results = ranked_doc_ids[:k]

    if not results:
        return 0.0

    relevant = set(relevant_doc_ids)
    hits = sum(1 for doc_id in results if doc_id in relevant)

    return hits / k


def ndcg_at_k(ranked_doc_ids, relevance_by_doc, k=10):
    """Normalized Discounted Cumulative Gain for ranked results."""
    if k <= 0:
        raise ValueError("k doit être supérieur à zéro.")

    results = ranked_doc_ids[:k]

    def dcg(doc_ids):
        return sum(
            (2 ** relevance_by_doc.get(doc_id, 0) - 1)
            / math.log2(position + 2)
            for position, doc_id in enumerate(doc_ids)
        )

    actual_dcg = dcg(results)

    ideal_relevances = sorted(
        relevance_by_doc.values(), reverse=True
    )[:k]

    ideal_doc_ids = [
        str(i) for i in range(len(ideal_relevances))
    ]
    ideal_relevance_map = {
        doc_id: relevance
        for doc_id, relevance in zip(
            ideal_doc_ids, ideal_relevances
        )
    }

    ideal_dcg = sum(
        (2 ** relevance - 1) / math.log2(position + 2)
        for position, relevance in enumerate(ideal_relevances)
    )

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg
