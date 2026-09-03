"""
The RAG chain: question -> retrieve top-k chunks -> generate answer.

Set RAG_LLM_BACKEND=groq (with GROQ_API_KEY set) to use a real LLM.
Defaults to the local extractive fallback, which needs no API key and no
internet — this is what runs inside this sandbox.
"""

import os

from .document_loader import load_faq
from .vectorstore import build_vectorstore
from .llm import LocalExtractiveLLM, GroqLLM


class RAGChatbot:
    def __init__(self, data_path: str, k: int = 3, llm_backend: str = None):
        docs = load_faq(data_path)
        print(f"Loaded and chunked into {len(docs)} sections.")
        self.vectorstore = build_vectorstore(docs)
        self.k = k

        backend = llm_backend or os.environ.get("RAG_LLM_BACKEND", "local")
        if backend == "groq":
            self.llm = GroqLLM()
        else:
            self.llm = LocalExtractiveLLM()

    def ask(self, question: str) -> dict:
        retrieved = self.vectorstore.similarity_search_with_score(question, k=self.k)
        docs = [d for d, score in retrieved]
        scores = [score for d, score in retrieved]

        answer = self.llm.generate(question, docs)

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"question": d.metadata.get("question", "?"), "score": round(float(s), 3)}
                for d, s in zip(docs, scores)
            ],
        }


if __name__ == "__main__":
    # Run this test block with: python -m src.rag_chain  (from the project root)
    # Running it directly as `python rag_chain.py` will fail — relative imports
    # only work when the file is loaded as part of its package.
    bot = RAGChatbot(data_path="data/payment_api_faq.md")

    test_questions = [
        "How do I get API credentials?",
        "What happens if a customer disputes a charge?",
        "What is KYC and why do I need it?",
        "What's the rate limit on production?",
        "How do I make a payment work with cryptocurrency?",  # not in the FAQ — tests honesty
    ]

    print("\n" + "=" * 70)
    for q in test_questions:
        result = bot.ask(q)
        print(f"\nQ: {result['question']}")
        print(f"A: {result['answer'][:400]}")
        print(f"Sources: {[s['question'] for s in result['sources']]}")
        print("-" * 70)
