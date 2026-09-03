"""
Turns (question + retrieved chunks) into an answer.

Two backends:
  - LocalExtractiveLLM: no API key, no internet — synthesizes an answer
    directly from the retrieved chunks. Good enough to prove the retrieval
    pipeline works end-to-end, but it's not a real LLM and won't paraphrase
    or reason across chunks.
  - GroqLLM: the real thing. Requires GROQ_API_KEY and internet access,
    which this sandbox doesn't have — run this locally.

Both implement the same generate(question, context_docs) -> str interface,
so swapping one for the other is a one-line change in rag_chain.py.
"""

import os
import re


class LocalExtractiveLLM:
    """No API, no internet. Picks the most relevant retrieved chunk and
    returns its content directly, prefixed for clarity. This exists so the
    retrieval pipeline can be fully tested and demoed in an offline
    environment — it is explicitly NOT a substitute for a real LLM's
    ability to synthesize an answer across multiple chunks."""

    def generate(self, question: str, context_docs) -> str:
        if not context_docs:
            return "I couldn't find anything relevant to that in the knowledge base."
        top = context_docs[0]
        answer = top.page_content
        # Strip the "### Question" header line if present, keep the answer body.
        lines = answer.split("\n", 1)
        body = lines[1].strip() if len(lines) > 1 else answer
        return f"[Local extractive mode — most relevant match]\n\n{body}"


class GroqLLM:
    """Real LLM generation via Groq's API (fast, generous free tier).
    Requires: pip install groq, and GROQ_API_KEY set in the environment.
    """

    def __init__(self, model: str = "openai/gpt-oss-20b"):
        from groq import Groq
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set GROQ_API_KEY in your environment (or a .env file) before using GroqLLM.")
        self.client = Groq(api_key=api_key)
        self.model = model

    def generate(self, question: str, context_docs) -> str:
        context = "\n\n".join(
            f"[{i+1}] {d.page_content}" for i, d in enumerate(context_docs))
        system_prompt = (
            "You are a support assistant for a payment gateway API. Answer the "
            "user's question using ONLY the context below. If the context doesn't "
            "contain the answer, say you don't have that information — do not "
            "invent details about the API. Cite which context number(s) you used."
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content
