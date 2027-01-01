from pathlib import Path
import pandas as pd
import streamlit as st
import networkx as nx
from src.semantic_search.data_pipeline import load_documents
from src.semantic_search.lexical import build_bm25, bm25_search, textrank_keywords, tfidf_keywords
from src.semantic_search.graph_rank import build_graph, pagerank_power_iteration, personalized_pagerank

st.set_page_config(page_title="SemanticScholar Search", page_icon="🔎", layout="wide")
st.title(" SemanticScholar Search")
st.caption("Recherche scientifique hybride : BM25, mots-clés TextRank et PageRank")

default_path = Path("data/processed/ogbn_arxiv_documents.parquet")
raw_demo = Path("data/raw/demo_documents.csv")
uploaded = st.sidebar.file_uploader("Importer un corpus CSV (doc_id, title, abstract, references)", type=["csv"])
path_text = st.sidebar.text_input("Ou chemin du corpus préparé", str(default_path if default_path.exists() else raw_demo))
if uploaded is not None:
    docs = load_documents(uploaded)
else:
    p = Path(path_text)
    if not p.exists():
        st.warning("Corpus introuvable. Exécutez d'abord la commande de prétraitement indiquée dans README.md.")
        st.stop()
    docs = load_documents(p)

if len(docs) < 100_000:
    st.warning(f"Corpus actuel : {len(docs):,} documents. Pour le benchmark final, le sujet exige au moins 100 000 documents.")
st.metric("Documents chargés", f"{len(docs):,}")

with st.spinner("Préparation de l'index lexical..."):
    bm25, tokenized = build_bm25(docs["text"].tolist())

edge_pairs = []
for _, row in docs.iterrows():
    refs = [x.strip() for x in str(row.get("references", "")).split(";") if x.strip()]
    edge_pairs.extend((str(row["doc_id"]), r) for r in refs)
graph = build_graph(docs["doc_id"].tolist(), edge_pairs)
if graph.number_of_edges() == 0:
    # For the demo only, a similarity graph makes the graph module testable.
    # Replace with real citations for academic experiments.
    st.info("Aucune citation trouvée : le PageRank sur citations ne sera pas informatif. Ajoutez une colonne references.")
pagerank, _ = pagerank_power_iteration(graph, alpha=0.85, max_iter=100)

query = st.text_input("Votre requête", "deep learning medical image diagnosis")
col1, col2, col3 = st.columns(3)
with col1: lambda_dense = st.slider("Poids sémantique λ₁", 0.0, 1.0, 0.5, 0.05)
with col2: lambda_bm25 = st.slider("Poids BM25 λ₂", 0.0, 1.0, 0.3, 0.05)
with col3: lambda_pr = st.slider("Poids PageRank λ₃", 0.0, 1.0, 0.2, 0.05)
top_k = st.slider("Nombre de résultats", 5, 20, 10)

if st.button("Rechercher", type="primary") and query.strip():
    results = bm25_search(query, bm25, tokenized, top_k=min(len(docs), max(top_k*5, top_k)))
    if not results:
        st.info("Aucun résultat.")
    else:
        # Baseline runnable without model downloads. Dense score remains explicitly unavailable.
        candidates = [i for i, _ in results]
        raw_lex = {i:s for i,s in results}
        lex_vals = [raw_lex[i] for i in candidates]
        pr_vals = [pagerank.get(str(docs.iloc[i]["doc_id"]), 0.0) for i in candidates]
        import numpy as np
        from src.semantic_search.ranking import hybrid_scores
        # With no dense encoder loaded, dense scores are zero and λ1 is reported as inactive.
        dense_vals = np.zeros(len(candidates))
        scores = hybrid_scores(dense_vals, lex_vals, pr_vals, lambda_dense, lambda_bm25, lambda_pr)
        order = np.argsort(scores)[::-1][:top_k]
        st.caption("Mode actuel : BM25 + PageRank. LSA/FastText/Sentence-BERT sont exécutés via le script d'expériences; branchez un encodeur pour activer le score dense.")
        for pos in order:
            i = candidates[int(pos)]
            row = docs.iloc[i]
            docid = str(row["doc_id"])
            with st.container(border=True):
                st.subheader(f"{int(np.where(order == pos)[0][0])+1}. {row['title'] or docid}")
                st.write(row["abstract"][:900] + ("…" if len(row["abstract"]) > 900 else ""))
                st.caption(f"ID : {docid} · BM25 : {raw_lex[i]:.4f} · PageRank : {pagerank.get(docid,0.0):.8g} · score affiché : {scores[int(pos)]:.4f}")
                c1, c2 = st.columns(2)
                c1.write("**Mots-clés TF-IDF/fréquence**")
                c1.write(", ".join(tfidf_keywords(row["text"], 5)) or "Aucun")
                c2.write("**Mots-clés TextRank**")
                c2.write(", ".join(textrank_keywords(row["text"], 5)) or "Aucun")
