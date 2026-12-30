
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from langchain_core.embeddings import Embeddings


class TfidfSvdEmbeddings(Embeddings):
    """A local, dependency-light Embeddings implementation.
    Must be `fit()` on the corpus once before use (fits the vocabulary and
    the SVD projection), then `embed_documents`/`embed_query` work like any
    other LangChain embeddings object.
    """

    def __init__(self, n_components: int = 100):
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self._fitted = False

    def fit(self, corpus: List[str]):
        tfidf = self.vectorizer.fit_transform(corpus)
        # SVD needs n_components < n_samples; clamp for tiny corpora.
        n_comp = min(self.svd.n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=max(n_comp, 2), random_state=42)
        self.svd.fit(tfidf)
        self._fitted = True
        return self

    def _encode(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call .fit(corpus) before embedding — the vocabulary and SVD projection are learned from the corpus.")
        tfidf = self.vectorizer.transform(texts)
        vecs = self.svd.transform(tfidf)
        # L2-normalize so cosine similarity (Chroma's default L2 distance then ranks the same way) behaves sensibly.
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return vecs / norms

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0].tolist()


def get_production_embeddings():
    """Sentence-transformer embeddings (downloads the model on first use)."""
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
