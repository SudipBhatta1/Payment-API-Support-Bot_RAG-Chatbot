import re
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_faq(path: str) -> List[Document]:
    text = Path(path).read_text(encoding="utf-8")

    # Break before every "## " or "### " header, so a category heading never
    # ends up at the tail of the previous answer.
    docs = []
    category = "General"
    for section in re.split(r"(?m)^(?=###? )", text):
        section = section.strip()
        if section.startswith("## "):
            category = section.split("\n", 1)[0].lstrip("#").strip()
        if not section.startswith("### "):
            continue  # titles and category headings are not answers
        title = section.split("\n", 1)[0].lstrip("#").strip()
        docs.append(Document(
            page_content=section,
            metadata={"source": Path(path).name, "category": category, "question": title},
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
