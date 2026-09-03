"""
Builds a Chroma vector store from the FAQ documents using our local
TF-IDF+SVD embeddings (see embeddings.py for why).
"""

from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma

from .embeddings import TfidfSvdEmbeddings


def build_vectorstore(docs: List[Document], persist_dir: str = "./chroma_db"):
    texts = [d.page_content for d in docs]

    embeddings = TfidfSvdEmbeddings(n_components=50)
    embeddings.fit(texts)

    store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="payment_faq",
    )
    return store


def load_vectorstore(persist_dir: str = "./chroma_db", embeddings=None):
    if embeddings is None:
        raise ValueError("Must pass the same fitted embeddings instance used to build the store.")
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name="payment_faq",
    )
