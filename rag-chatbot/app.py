import os

import gradio as gr
from dotenv import load_dotenv

from src.rag_chain import RAGChatbot

load_dotenv()  # reads GROQ_API_KEY (and RAG_LLM_BACKEND, if set) from .env

print("Initializing RAG chatbot (loading FAQ, building vector store)...")
bot = RAGChatbot(data_path="data/payment_api_faq.md")
print("Ready.")


def respond(message, history):
    result = bot.ask(message)
    sources = ", ".join(s["question"] for s in result["sources"][:2])
    return f"{result['answer']}\n\n*Retrieved from: {sources}*"


mode = "Groq LLM" if os.environ.get("RAG_LLM_BACKEND") == "groq" else "local extractive (no LLM)"

demo = gr.ChatInterface(
    fn=respond,
    title="Payment API Support Bot (RAG demo)",
    description=(
        "Ask about the payment gateway API — authentication, payments, refunds, "
        "rate limits, or KYC. Answers are retrieved from the FAQ in data/payment_api_faq.md.\n\n"
        f"Answer mode: **{mode}**."
    ),
    examples=[
        "How do I get API credentials?",
        "What happens if a customer disputes a charge?",
        "What is KYC?",
        "What are the rate limits?",
    ],
)

if __name__ == "__main__":
    demo.launch()
