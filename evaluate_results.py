
import pandas as pd

from src.semantic_search.evaluation import (
    precision_at_k,
    ndcg_at_k,
)

RANKINGS_FILE = "outputs/tables/top10_lexical_vs_pagerank.csv"
JUDGMENTS_FILE = "data/raw/relevance_judgments_demo.csv"

rankings = pd.read_csv(RANKINGS_FILE)
judgments = pd.read_csv(JUDGMENTS_FILE)

methods = {
    "BM25": "lexical_rank",
    "Hybrid Ranking": "hybrid_rank",
}

results = []

for query_id in sorted(judgments["query_id"].unique()):
    query_rankings = rankings[
        rankings["query_id"] == query_id
    ]

    query_judgments = judgments[
        judgments["query_id"] == query_id
    ]

    # Tous les jugements connus pour cette requête
    relevance = dict(
        zip(
            query_judgments["doc_id"],
            query_judgments["relevance"],
        )
    )

    relevant_docs = {
        doc_id
        for doc_id, grade in relevance.items()
        if grade > 0
    }

    for method, rank_column in methods.items():
        ranked_docs = (
            query_rankings
            .sort_values(rank_column)["doc_id"]
            .tolist()
        )

        results.append({
            "query_id": query_id,
            "method": method,
            "Precision@10": precision_at_k(
                ranked_docs, relevant_docs, k=10
            ),
            "NDCG@10": ndcg_at_k(
                ranked_docs, relevance, k=10
            ),
        })

results_df = pd.DataFrame(results)

print("\n=== ÉVALUATION PAR REQUÊTE ===")
print(results_df.to_string(index=False))

print("\n=== MOYENNES DES MÉTRIQUES ===")
summary = (
    results_df.groupby("method")[
        ["Precision@10", "NDCG@10"]
    ]
    .mean()
    .reset_index()
)

print(summary.to_string(index=False))

results_df.to_csv(
    "outputs/tables/evaluation_all_queries.csv",
    index=False,
)

summary.to_csv(
    "outputs/tables/evaluation_summary.csv",
    index=False,
)

print("\nFichiers créés :")
print("- outputs/tables/evaluation_all_queries.csv")
print("- outputs/tables/evaluation_summary.csv")
