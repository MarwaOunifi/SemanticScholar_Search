"""LSA, FastText document vectors and Sentence-BERT embeddings."""
from __future__ import annotations
import time
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from .lexical import tokenize

class LSAEncoder:
    def __init__(self, n_components=300, random_state=42):
        self.n_components = n_components
        self.model = None
        self.vectorizer = None
        self.matrix = None
        self.fit_seconds = None

    def fit(self, texts, tfidf_vectorizer=None, tfidf_matrix=None):
        start = time.perf_counter()
        if tfidf_matrix is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(stop_words="english", max_features=200_000)
            tfidf_matrix = self.vectorizer.fit_transform(texts)
        else:
            self.vectorizer = tfidf_vectorizer
        n_components = max(1, min(self.n_components, tfidf_matrix.shape[0]-1, tfidf_matrix.shape[1]-1))
        if tfidf_matrix.shape[0] < 3 or tfidf_matrix.shape[1] < 3:
            raise ValueError("Corpus trop petit pour une réduction LSA utile.")
        self.model = TruncatedSVD(n_components=n_components, random_state=42)
        self.matrix = normalize(self.model.fit_transform(tfidf_matrix))
        self.fit_seconds = time.perf_counter() - start
        return self

    def encode_query(self, query):
        q = self.vectorizer.transform([query])
        return normalize(self.model.transform(q))

    def search(self, query, top_k=10):
        q = self.encode_query(query)
        scores = cosine_similarity(q, self.matrix)[0]
        ids = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in ids]

class FastTextDocEncoder:
    def __init__(self, vector_size=100, epochs=10, min_count=1):
        self.vector_size, self.epochs, self.min_count = vector_size, epochs, min_count
        self.model = None
        self.matrix = None
        self.fit_seconds = None

    def fit(self, texts):
        from gensim.models import FastText
        start = time.perf_counter()
        tokenized = [tokenize(t) for t in texts]
        self.model = FastText(sentences=tokenized, vector_size=self.vector_size,
                              window=5, min_count=self.min_count, workers=1, epochs=self.epochs)
        self.matrix = normalize(np.vstack([self._doc_vector(doc) for doc in tokenized]))
        self.fit_seconds = time.perf_counter() - start
        return self

    def _doc_vector(self, tokens):
        vectors = [self.model.wv[t] for t in tokens if t in self.model.wv]
        return np.mean(vectors, axis=0) if vectors else np.zeros(self.vector_size)

    def search(self, query, top_k=10):
        q = normalize(self._doc_vector(tokenize(query)).reshape(1, -1))
        scores = cosine_similarity(q, self.matrix)[0]
        ids = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in ids]

class SentenceBERTEncoder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", batch_size=32):
        self.model_name, self.batch_size = model_name, batch_size
        self.model = None
        self.matrix = None
        self.fit_seconds = None

    def fit(self, texts):
        from sentence_transformers import SentenceTransformer
        start = time.perf_counter()
        self.model = SentenceTransformer(self.model_name, device="cpu")
        self.matrix = self.model.encode(texts, batch_size=self.batch_size, show_progress_bar=True,
                                        convert_to_numpy=True, normalize_embeddings=True)
        self.fit_seconds = time.perf_counter() - start
        return self

    def search(self, query, top_k=10):
        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        scores = self.matrix @ q[0]
        ids = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in ids]
