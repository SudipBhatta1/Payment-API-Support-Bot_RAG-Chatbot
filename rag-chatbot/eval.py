import sys

from src.document_loader import load_faq
from src.vectorstore import build_vectorstore

# (question, start of the FAQ heading that should be retrieved)
CASES = [
    ("Where do I sign up to get an API key?", "How do I get API credentials"),
    ("Is there a test mode with fake money?", "What environments"),
    ("What header do I send with each request?", "How does authentication"),
    ("How can I check a webhook is not forged?", "What is HMAC"),
    ("What are the steps to accept a payment?", "What is the basic payment flow"),
    ("Why not rely on the browser redirect?", "Why use webhooks"),
    ("Can customers pay with a mobile wallet?", "What currencies"),
    ("How long until card money settles?", "What currencies"),
    ("Can I get my money back to the customer?", "How do I issue a refund"),
    ("Can I refund only part of an order?", "How do I issue a refund"),
    ("What is a chargeback?", "What happens if a customer disputes"),
    ("What's the rate limit on production?", "What are the API rate limits"),
    ("How many requests can I send per minute?", "What are the API rate limits"),
    ("What does error 409 mean?", "What do the common error codes"),
    ("Why must I verify my identity?", "What is KYC"),
    ("How many days does merchant approval take?", "How long does merchant"),
]

backend = sys.argv[1] if len(sys.argv) > 1 else "tfidf"
store = build_vectorstore(load_faq("data/payment_api_faq.md"), backend)
top1 = top3 = 0
for question, expected in CASES:
    titles = [d.metadata["question"] for d in store.similarity_search(question, k=3)]
    hits = [t.startswith(expected) for t in titles]
    top1 += hits[0]
    top3 += any(hits)
    if not hits[0]:
        print(f"MISS: {question!r} -> {titles[0]!r}")
print(f"{backend}: top-1 {top1}/{len(CASES)}, top-3 {top3}/{len(CASES)}")
