"""
Local embedding backend — no external API or model download required.

Why this exists: real deployments should use a proper embedding model
(sentence-transformers, OpenAI, Cohere, etc.) because they capture semantic
meaning, not just word overlap. This sandbox has no internet access to
Hugging Face's model hub, so a real embedding model can't be downloaded
here. Rather than fake results, this implements a genuinely-working local
alternative — TF-IDF vectors reduced to a dense space with Truncated SVD
(the same "latent semantic analysis" idea behind early semantic search) —
that plugs into the exact same LangChain `Embeddings` interface. Swapping
it for a real model in production is a one-line change (see
get_production_embeddings() below).

This is a legitimate technique on its own (LSA / TF-IDF+SVD predates neural
embeddings and still works reasonably for small, single-domain corpora like
this FAQ), but it will not generalize as well as a transformer embedding
model to paraphrased or out-of-vocabulary queries. That trade-off is worth
knowing and being able to explain, not just working around silently.
"""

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
        # L2-normalize so cosine similarity (what Chroma uses by default) behaves sensibly.
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return vecs / norms

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0].tolist()


def get_production_embeddings():
    """
    The real embedding backend to use once this runs somewhere with
    internet access to Hugging Face (or swap for OpenAIEmbeddings if using
    the OpenAI API instead). Not used in this sandbox — see module docstring.
    """
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
