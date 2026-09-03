# Payment API Support Bot — RAG Chatbot

A Retrieval-Augmented Generation chatbot that answers developer questions about
a payment gateway API by retrieving relevant sections from a knowledge base and
generating grounded answers — instead of an LLM guessing from general training
data (which is exactly how you get confidently wrong answers about a specific
API's behavior).

## Why this project
Built for an AI Engineer Intern application focused on GenAI, LLMs, and RAG.
The knowledge base (`data/payment_api_faq.md`) is a generic payment-gateway API
FAQ I wrote myself — covering authentication, webhooks, refunds, disputes,
rate limits, and KYC — chosen to be thematically relevant to a fintech/payments
company without depending on any single company's proprietary content.

## Pipeline
1. **Load & chunk** — the FAQ is split by question (`### `) rather than blindly
   by character count, so each retrieved chunk is a complete, self-contained
   Q&A pair instead of a half-answer.
2. **Embed** — each chunk is converted to a vector. See "About the embedding
   model" below for an important caveat on this.
3. **Store** — vectors go into a local ChromaDB collection.
4. **Retrieve** — a user's question is embedded and compared against stored
   vectors; the top-k most similar chunks come back.
5. **Generate** — the retrieved chunks are handed to an LLM with an instruction
   to answer *only* from that context and admit it when the answer isn't there
   — this is what actually prevents hallucination, not just "using RAG."

## Results & an honest limitation I found
Testing with 5 questions (see `src/rag_chain.py`'s `__main__` block), retrieval
worked well for most — e.g. "How do I get API credentials?" correctly pulled the
credentials section first. But two failures are worth documenting rather than
hiding:

- **"What's the rate limit on production?"** retrieved "What environments are
  available?" as the top match instead of the actual rate-limits section. Both
  chunks mention "production," so a bag-of-words-style embedding conflates them
  even though the actual answer is elsewhere.
- **"How do I make a payment work with cryptocurrency?"** (a question with no
  answer in the FAQ) still returned a confident-looking top match, because the
  local extractive fallback has no way to recognize "nothing here is actually
  relevant" — it just returns whatever scored highest.

Both point to the same root cause, explained below.

## About the embedding model (read this — it's the main design decision here)
This project should use a real embedding model (sentence-transformers or
OpenAI's embeddings) — they capture *semantic* meaning, so "rate limit" and
"how many requests can I make" would be recognized as related even with no
shared words. This sandbox has no internet access to Hugging Face's model hub,
so I couldn't download one here.

Rather than fake results or skip the working-pipeline part of this project, I
implemented `src/embeddings.py` using **TF-IDF + Truncated SVD** (essentially
classic Latent Semantic Analysis) as a fully local, no-download stand-in that
plugs into the exact same LangChain `Embeddings` interface a real model would.
It's a legitimate technique — it predates neural embeddings and still works
reasonably for small, single-domain text — but it's fundamentally word-overlap-based, which is
exactly why it confused two chunks that both mention "production" above. That's not a
bug I fixed by tuning; it's the actual tradeoff of this approach, and part of why
you'd choose a real embedding model in production.

**To use a real embedding model**, swap one line in `src/vectorstore.py`:
```python
from embeddings import get_production_embeddings
embeddings = get_production_embeddings()  # sentence-transformers, needs internet
```

## About the LLM
Two backends, same interface (`src/llm.py`):
- **`LocalExtractiveLLM`** (default, what ran in this sandbox) — no API key, no
  internet, just returns the top retrieved chunk directly. Proves the retrieval
  pipeline works end to end, but it's not a real LLM — it can't paraphrase,
  synthesize across multiple chunks, or say "I don't know" (see the crypto
  question above).
- **`GroqLLM`** — the real thing. Free tier, fast inference. To use it:
  ```bash
  pip install groq
  export GROQ_API_KEY=your_key_here
  export RAG_LLM_BACKEND=groq
  python app.py
  ```
  With a real LLM, the crypto question above should correctly come back as
  "I don't have that information" instead of a wrong confident answer — worth
  testing and adding to this README as a before/after once you have a key.

## Tools & stack
- **Python 3**
- **LangChain** — document loading, text splitting, retrieval chain, embeddings interface
- **ChromaDB** — local vector database
- **scikit-learn** — TF-IDF + SVD (local embedding stand-in)
- **Groq API** — LLM generation (Llama 3.1 8B, free tier)
- **Gradio** — chat UI

## Project structure
```
rag-chatbot/
├── data/
│   └── payment_api_faq.md      # knowledge base
├── src/
│   ├── document_loader.py      # load + chunk by Q&A section
│   ├── embeddings.py           # local TF-IDF+SVD embeddings (+ production swap-in)
│   ├── vectorstore.py          # Chroma setup
│   ├── llm.py                  # LocalExtractiveLLM + GroqLLM
│   └── rag_chain.py            # ties retrieval + generation together, has test questions
├── app.py                      # Gradio chat interface
├── requirements.txt
└── README.md
```

## Run it
```bash
pip install -r requirements.txt
python app.py                    # local mode, no API key needed
# or, for real LLM answers:
export GROQ_API_KEY=your_key
export RAG_LLM_BACKEND=groq
python app.py
```

## What I'd do with more time
- Swap in a real embedding model and compare retrieval quality directly against
  the TF-IDF+SVD baseline on the same test questions — I'd expect the rate-limit
  question to resolve correctly
- Add a similarity-score threshold so low-confidence retrievals return "I don't
  know" instead of a wrong top match
- Deploy on Hugging Face Spaces for a live demo
- Add conversation memory so follow-up questions ("what about partial ones?"
  after asking about refunds) resolve correctly
