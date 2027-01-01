"""Generate honest, reproducible experiment outputs."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.semantic_search.data_pipeline import load_documents
from src.semantic_search.lexical import build_bm25, bm25_search, tfidf_keywords, textrank_keywords
from src.semantic_search.graph_rank import build_graph, pagerank_power_iteration
from src.semantic_search.embeddings import LSAEncoder, FastTextDocEncoder, SentenceBERTEncoder
from src.semantic_search.ranking import hybrid_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--skip-transformers", action="store_true")
    parser.add_argument("--skip-fasttext", action="store_true")
    args = parser.parse_args()

    out = Path("outputs")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    docs = load_documents(args.input)
    texts = docs["text"].fillna("").astype(str).tolist()
    print(f"Corpus chargé : {len(docs):,} documents")
    if len(docs) < 100_000:
        print("AVERTISSEMENT : ce corpus ne satisfait pas le seuil de 100 000 documents du sujet.")

    # 1. Benchmark des encodeurs
    measurements = []
    for name, cls, skip in [
        ("LSA", LSAEncoder, False),
        ("FastText", FastTextDocEncoder, args.skip_fasttext),
        ("Sentence-BERT", SentenceBERTEncoder, args.skip_transformers),
    ]:
        if skip:
            measurements.append({"method": name, "status": "skipped_by_user",
                                 "fit_seconds": None, "query_seconds": None})
            continue
        try:
            encoder = cls()
            start = time.perf_counter()
            encoder.fit(texts)
            fit_s = getattr(encoder, "fit_seconds", time.perf_counter() - start)
            qstart = time.perf_counter()
            encoder.search("deep learning medical diagnosis", top_k=min(10, len(docs)))
            query_s = time.perf_counter() - qstart
            matrix = getattr(encoder, "matrix", None)
            measurements.append({
                "method": name, "status": "measured", "fit_seconds": fit_s,
                "query_seconds": query_s,
                "index_size_mb": float(matrix.nbytes / 1024**2)
                if matrix is not None and hasattr(matrix, "nbytes") else None,
            })
            print(f"{name}: encodage={fit_s:.2f}s, requête={query_s:.4f}s")
        except Exception as exc:
            measurements.append({"method": name, "status": "unavailable",
                                 "fit_seconds": None, "query_seconds": None,
                                 "note": str(exc)[:300]})
            print(f"{name} indisponible : {exc}")
    pd.DataFrame(measurements).to_csv(out / "tables/embedding_comparison.csv", index=False)

    # 2. Comparaison TF-IDF / TextRank
    keyword_rows = []
    for _, row in docs.head(20).iterrows():
        text_value = str(row.get("text", "") or "")
        keyword_rows.append({
            "doc_id": row["doc_id"], "title": row["title"],
            "tfidf_keywords": ", ".join(tfidf_keywords(text_value, 5)),
            "textrank_keywords": ", ".join(textrank_keywords(text_value, 5)),
        })
    pd.DataFrame(keyword_rows).to_csv(out / "tables/keyword_comparison.csv", index=False)

    # 3. Graphe de citations et convergence PageRank
    edge_pairs = []
    for _, row in docs.iterrows():
        refs = [x.strip() for x in str(row.get("references", "") or "").split(";") if x.strip()]
        edge_pairs.extend((str(row["doc_id"]), ref) for ref in refs)
    graph = build_graph(docs["doc_id"].astype(str).tolist(), edge_pairs)

    conv_rows = []
    for alpha in (0.5, 0.85, 0.95):
        _, history = pagerank_power_iteration(graph, alpha=alpha, max_iter=100, tol=1e-10)
        for iteration, delta in enumerate(history, start=1):
            conv_rows.append({"alpha": alpha, "iteration": iteration, "l1_delta": delta})
    conv = pd.DataFrame(conv_rows)
    conv.to_csv(out / "tables/pagerank_convergence.csv", index=False)
    if not conv.empty:
        plt.figure()
        for alpha, group in conv.groupby("alpha"):
            plt.plot(group["iteration"], group["l1_delta"], label=f"alpha={alpha}")
        plt.yscale("log")
        plt.xlabel("Itération")
        plt.ylabel("||r(t+1)-r(t)||1")
        plt.title("Convergence PageRank")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "figures/pagerank_convergence.png", dpi=160)
        plt.close()

    # 4. BM25 et reclassement hybride sur Q1, Q2 et Q3.
    # Le score hybride reclasse les candidats du Top-10 BM25.
    test_queries = [
        ("Q1", "deep learning medical image analysis"),
        ("Q2", "information retrieval BM25 ranking"),
        ("Q3", "word embeddings semantic search"),
    ]
    bm25, tokenized = build_bm25(texts)
    pagerank_map, _ = pagerank_power_iteration(graph, alpha=0.85)

    sbert = None
    if not args.skip_transformers:
        try:
            sbert = SentenceBERTEncoder()
            sbert.fit(texts)
        except Exception as exc:
            print(f"Sentence-BERT indisponible pour le classement hybride : {exc}")

    ranking_rows = []
    for query_id, query in test_queries:
        base_results = bm25_search(query, bm25, tokenized, top_k=min(10, len(docs)))
        if not base_results:
            print(f"Aucun résultat BM25 pour {query_id}: {query}")
            continue

        dense_map = {}
        if sbert is not None:
            dense_map = {int(i): float(score) for i, score in sbert.search(query, top_k=len(docs))}

        candidate_indices = [int(i) for i, _ in base_results]
        bm25_scores = [float(score) for _, score in base_results]
        dense_scores = [float(dense_map.get(i, 0.0)) for i in candidate_indices]
        pagerank_scores = [
            float(pagerank_map.get(str(docs.iloc[i]["doc_id"]), 0.0))
            for i in candidate_indices
        ]
        combined_scores = hybrid_scores(
            dense_scores=dense_scores, bm25_scores=bm25_scores,
            pagerank_scores=pagerank_scores,
            lambda_dense=0.5, lambda_bm25=0.3, lambda_pr=0.2,
        )

        query_rows = []
        for pos, (i, bm_score) in enumerate(base_results, start=1):
            query_rows.append({
                "query_id": query_id, "query": query,
                "doc_id": str(docs.iloc[i]["doc_id"]),
                "title": str(docs.iloc[i]["title"]),
                "lexical_rank": pos, "bm25_score": float(bm_score),
                "dense_score": dense_scores[pos - 1],
                "pagerank": pagerank_scores[pos - 1],
                "hybrid_score": float(combined_scores[pos - 1]),
            })
        query_df = pd.DataFrame(query_rows)
        query_df["pagerank_rank"] = query_df["pagerank"].rank(method="first", ascending=False).astype(int)
        query_df["hybrid_rank"] = query_df["hybrid_score"].rank(method="first", ascending=False).astype(int)
        query_df["rank_change"] = query_df["lexical_rank"] - query_df["hybrid_rank"]
        ranking_rows.extend(query_df.to_dict("records"))

    # Important: sauvegarder une seule fois, après avoir traité les trois requêtes.
    ranking_df = pd.DataFrame(ranking_rows)
    ranking_df.to_csv(out / "tables/top10_lexical_vs_pagerank.csv", index=False)
    print("Classements générés pour Q1, Q2 et Q3.")
    if not ranking_df.empty:
        print(ranking_df.groupby("query_id").size())

        # Graphique Q1 uniquement ; le CSV conserve les trois requêtes.
        plot_df = ranking_df[ranking_df["query_id"] == "Q1"].sort_values("lexical_rank").copy()
        if not plot_df.empty:
            plt.figure(figsize=(12, 6))
            plt.plot(plot_df["lexical_rank"], plot_df["hybrid_rank"],
                     marker="o", label="Hybrid Ranking")
            plt.plot(plot_df["lexical_rank"], plot_df["lexical_rank"],
                     linestyle="--", label="BM25 (référence)")
            plt.xticks(range(1, len(plot_df) + 1))
            plt.yticks(range(1, len(plot_df) + 1))
            plt.gca().invert_yaxis()
            plt.xlabel("Rang BM25")
            plt.ylabel("Rang final")
            plt.title("Comparaison BM25 vs Hybrid Ranking — Q1")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(out / "figures/hybrid_vs_bm25.png", dpi=150)
            plt.close()
            print("Graphique sauvegardé : outputs/figures/hybrid_vs_bm25.png")
    else:
        print("Aucun classement n'a été produit.")

    metadata = {
        "input": str(args.input),
        "demo_mode": bool(args.demo),
        "document_count": int(len(docs)),
        "minimum_required_documents": 100_000,
        "meets_minimum_corpus_size": bool(len(docs) >= 100_000),
        "ranking_queries": [query_id for query_id, _ in test_queries],
        "ranking_candidates": "Top-10 BM25 candidates re-ranked by hybrid score",
    }
    with open(out / "tables/run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("Expériences terminées. Consultez outputs/tables et outputs/figures.")
    print("Les tableaux indiquent les mesures réellement effectuées et les modèles indisponibles.")


if __name__ == "__main__":
    main()
