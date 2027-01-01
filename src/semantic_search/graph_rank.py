"""Sparse-graph PageRank and personalized PageRank."""
from __future__ import annotations
import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix

def build_graph(doc_ids, edge_pairs):
    graph = nx.DiGraph()
    graph.add_nodes_from(map(str, doc_ids))
    allowed = set(graph.nodes)
    graph.add_edges_from((str(s), str(t)) for s, t in edge_pairs
                         if str(s) in allowed and str(t) in allowed and str(s) != str(t))
    return graph

def pagerank_power_iteration(graph, alpha=0.85, max_iter=100, tol=1e-8, personalization=None):
    """Power iteration with dangling-node redistribution and L1 convergence history."""
    nodes = list(graph.nodes())
    n = len(nodes)
    if n == 0:
        return {}, []
    idx = {node: i for i, node in enumerate(nodes)}
    rows, cols, vals = [], [], []
    outdegree = dict(graph.out_degree())
    for source, target in graph.edges():
        rows.append(idx[target])
        cols.append(idx[source])
        vals.append(1.0 / outdegree[source])
    transition = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=float)

    if personalization:
        p = np.array([max(0.0, float(personalization.get(node, 0.0))) for node in nodes])
        if p.sum() == 0:
            p = np.ones(n) / n
        else:
            p /= p.sum()
    else:
        p = np.ones(n) / n

    dangling = np.array([1.0 if outdegree[node] == 0 else 0.0 for node in nodes])
    rank = p.copy()
    history = []
    for _ in range(max_iter):
        new_rank = alpha * (transition @ rank + p * np.dot(dangling, rank)) + (1-alpha) * p
        delta = float(np.abs(new_rank - rank).sum())
        history.append(delta)
        rank = new_rank
        if delta < tol:
            break
    return {node: float(rank[idx[node]]) for node in nodes}, history

def personalized_pagerank(graph, seed_nodes, alpha=0.85, max_iter=100, tol=1e-8):
    seeds = list(dict.fromkeys(str(x) for x in seed_nodes if str(x) in graph))
    if not seeds:
        return pagerank_power_iteration(graph, alpha, max_iter, tol)
    return pagerank_power_iteration(graph, alpha, max_iter, tol, {s: 1.0 for s in seeds})
