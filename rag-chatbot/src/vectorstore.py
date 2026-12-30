

import os
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .embeddings import TfidfSvdEmbeddings, get_production_embeddings


def build_vectorstore(docs: List[Document], backend: str = None):
    backend = backend or os.environ.get("EMBEDDING_BACKEND", "tfidf")
    if backend == "tfidf":
        embeddings = TfidfSvdEmbeddings(n_components=50)
        embeddings.fit([d.page_content for d in docs])
    elif backend == "minilm":
        embeddings = get_production_embeddings()
    else:
        raise ValueError(f"Unknown EMBEDDING_BACKEND: {backend}")

    # Fixed ids make a second build in the same process overwrite, not append.
    return Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        ids=[str(i) for i in range(len(docs))],
        collection_name=f"payment_faq_{backend}",
    )
