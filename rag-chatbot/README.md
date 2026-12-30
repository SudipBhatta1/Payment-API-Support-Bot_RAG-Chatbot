# Payment API Support Bot — RAG Chatbot

A Retrieval-Augmented Generation chatbot that answers developer questions about
a payment gateway API by retrieving relevant sections from a knowledge base and
generating grounded answers — instead of an LLM guessing from general training
data (which is exactly how you get confidently wrong answers about a specific
API's behavior).

## Knowledge base

`data/payment\\\_api\\\_faq.md` is a generic payment-gateway FAQ I wrote, covering
authentication, webhooks, refunds, disputes, rate limits and KYC.

## Pipeline

1. **Load \& chunk** — the FAQ is split by question (`### `) rather than blindly
by character count, so each retrieved chunk is a complete, self-contained
Q\&A pair instead of a half-answer.
2. **Embed** — each chunk is converted to a vector. See "About the embedding
model" below for an important caveat on this.
3. **Store** — vectors go into a local ChromaDB collection.
4. **Retrieve** — a user's question is embedded and compared against stored
vectors; the top-k most similar chunks come back.
5. **Generate** — the retrieved chunks are handed to an LLM with an instruction
to answer *only* from that context and admit it when the answer isn't there
— this is what actually prevents hallucination, not just "using RAG."

## Evaluating retrieval

```bash
python eval.py          # TF-IDF + SVD baseline
python eval.py minilm   # all-MiniLM-L6-v2
```

TF-IDF + Truncated SVD is the default because it runs with no model download.
It relies on word overlap, so paraphrased questions can retrieve the wrong
section. To use MiniLM in the app, set `EMBEDDING\\\_BACKEND=minilm`.

## Answer generation

* **Local extractive** (default): returns the top chunk as is. It cannot
decline out-of-scope questions.
* **Groq** (`openai/gpt-oss-20b`): set `GROQ\\\_API\\\_KEY` and
`RAG\\\_LLM\\\_BACKEND=groq`. The system prompt asks the model to answer only from
the retrieved context and to say when it doesn't know.

## Tools \& stack

* **Python 3**
* **LangChain** — document loading, text splitting, retrieval chain, embeddings interface
* **ChromaDB** — local vector database
* **scikit-learn** — TF-IDF + SVD (local embedding stand-in)
* **Groq API** — LLM generation (openai/gpt-oss-20b)
* **Gradio** — chat UI

## Project structure

```
rag-chatbot/
├── data/
│   └── payment\\\_api\\\_faq.md      # knowledge base
├── src/
│   ├── document\\\_loader.py      # load + chunk by Q\\\&A section
│   ├── embeddings.py           # TF-IDF+SVD and MiniLM embeddings
│   ├── vectorstore.py          # Chroma setup
│   ├── llm.py                  # LocalExtractiveLLM + GroqLLM
│   └── rag\\\_chain.py            # ties retrieval + generation together, has test questions
├── eval.py                     # retrieval accuracy test
├── app.py                      # Gradio chat interface
├── requirements.txt
└── README.md
```

## Run it

```bash
pip install -r requirements.txt
python app.py                    # local mode, no API key needed
# or, for real LLM answers:
export GROQ\\\_API\\\_KEY=
export RAG\\\_LLM\\\_BACKEND=groq
python app.py
```

## Next steps

* Add a similarity threshold so weak retrievals return "I don't know"
* Test Groq refusals on out-of-scope questions
* Deploy a live demo and add conversation memory

