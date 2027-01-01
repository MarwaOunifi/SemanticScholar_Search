"""Lexical retrieval, keyword extraction and TextRank."""
from __future__ import annotations
import re
from collections import Counter, defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi
import networkx as nx

EN_STOP = set("""
a an the and or but if while of at by for with about against between into through
during before after above below to from up down in out on off over under again further
is are was were be been being have has had do does did this that these those it its
as not no can could should would may might will shall we they them their you your i he she
""".split())

def tokenize(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{1,}", str(text).lower())
    return [w for w in words if w not in EN_STOP and len(w) > 1]

def build_tfidf(texts):
    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2),
        max_features=300_000, sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix

def build_bm25(texts):
    tokenized = [tokenize(t) for t in texts]
    return BM25Okapi(tokenized), tokenized

def bm25_search(query, bm25, tokenized, top_k=10):
    scores = np.asarray(bm25.get_scores(tokenize(query)), dtype=float)
    order = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in order]

def tfidf_keywords(text, top_k=5):
    tokens = tokenize(text)
    if not tokens:
        return []
    counts = Counter(tokens)
    return [w for w, _ in counts.most_common(top_k)]

def textrank_keywords(text, top_k=5, window=4):
    tokens = tokenize(text)
    if len(tokens) < 2:
        return tokens[:top_k]
    graph = nx.Graph()
    graph.add_nodes_from(set(tokens))
    for i, word in enumerate(tokens):
        for other in tokens[i + 1:i + window]:
            if word != other:
                if graph.has_edge(word, other):
                    graph[word][other]["weight"] += 1.0
                else:
                    graph.add_edge(word, other, weight=1.0)
    if graph.number_of_edges() == 0:
        return tfidf_keywords(text, top_k)
    scores = nx.pagerank(graph, weight="weight")
    return [word for word, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]]

def top_ngrams(texts, n=2, top_k=30, min_count=2):
    """Return n-grams ranked by PMI, with minimum-frequency filtering.

    For n=2, PMI(w1,w2)=log(P(w1,w2)/(P(w1)P(w2))). For n=3, the
    joint probability is compared with the product of the unigram probabilities.
    This is an exploratory corpus-level implementation; large corpora should be
    processed in partitions and aggregated.
    """
    unigram_counts = Counter()
    ngram_counts = Counter()
    total_tokens = 0
    for text in texts:
        tokens = tokenize(text)
        unigram_counts.update(tokens)
        total_tokens += len(tokens)
        if len(tokens) >= n:
            ngram_counts.update(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))
    total_ngrams = sum(ngram_counts.values())
    if not total_tokens or not total_ngrams:
        return []
    import math
    ranked = []
    for gram, count in ngram_counts.items():
        if count < min_count:
            continue
        p_joint = count / total_ngrams
        p_parts = 1.0
        for token in gram:
            p_parts *= unigram_counts[token] / total_tokens
        if p_joint > 0 and p_parts > 0:
            ranked.append((" ".join(gram), float(math.log(p_joint / p_parts)), int(count)))
    ranked.sort(key=lambda item: (item[1], item[2]), reverse=True)
    return ranked[:top_k]
