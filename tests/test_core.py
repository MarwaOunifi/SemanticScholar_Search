import pandas as pd
from src.semantic_search.data_pipeline import load_documents
from src.semantic_search.graph_rank import build_graph, pagerank_power_iteration, personalized_pagerank
from src.semantic_search.lexical import tfidf_keywords, textrank_keywords

def test_data_cleaning(tmp_path):
    p = tmp_path / "docs.csv"
    pd.DataFrame([{"doc_id":"1","title":"  Title ","abstract":"A   summary","references":""},
                   {"doc_id":"1","title":"duplicate","abstract":"x","references":""}]).to_csv(p,index=False)
    df = load_documents(p)
    assert len(df) == 1
    assert df.iloc[0]["title"] == "Title"

def test_pagerank_sums_to_one():
    g = build_graph(["a","b","c"], [("a","b"),("b","a")])
    ranks, history = pagerank_power_iteration(g)
    assert abs(sum(ranks.values()) - 1) < 1e-6
    assert len(history) > 0

def test_ppr():
    g = build_graph(["a","b","c"], [("a","b"),("b","c"),("c","a")])
    ranks, _ = personalized_pagerank(g, ["a"])
    assert abs(sum(ranks.values()) - 1) < 1e-6

def test_keywords():
    text = "Neural networks support medical image diagnosis. Neural models learn image features."
    assert len(tfidf_keywords(text, 5)) > 0
    assert len(textrank_keywords(text, 5)) > 0
