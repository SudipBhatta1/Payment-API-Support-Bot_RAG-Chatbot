"""
Load the FAQ markdown file and split it into chunks for retrieval.

Chunking strategy: split on the markdown structure first (### question
headers act as natural boundaries), falling back to a recursive character
splitter for anything longer than the target chunk size. Splitting a Q&A
document mid-answer would hand the LLM half a fact with no way to know it's
incomplete — chunking by question keeps each retrieved piece self-contained.
"""

from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_faq(path: str) -> List[Document]:
    text = Path(path).read_text(encoding="utf-8")

    # Split on "### " (each Q&A pair) rather than blindly by character count.
    raw_sections = text.split("\n### ")
    sections = []
    current_category = "General"
    for i, section in enumerate(raw_sections):
        if i == 0:
            # Everything before the first "### " — may contain "## Category" headers.
            for sub in section.split("\n## "):
                if sub.strip():
                    sections.append(sub.strip())
            continue
        sections.append("### " + section.strip())

    docs = []
    for section in sections:
        if not section.strip():
            continue
        lines = section.strip().split("\n")
        title = lines[0].lstrip("#").strip()
        docs.append(Document(
            page_content=section.strip(),
            metadata={"source": Path(path).name, "question": title},
        ))

    # Safety net: if any section is still too long, split it further.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100, separators=["\n\n", "\n", ". ", " "]
    )
    final_docs = []
    for doc in docs:
        if len(doc.page_content) > 800:
            final_docs.extend(splitter.split_documents([doc]))
        else:
            final_docs.append(doc)

    return final_docs
