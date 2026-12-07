# build_index.py - run this ONCE (and again whenever you add or change documents).
# It reads every .txt, .md, and .pdf file in the rag_docs folder, splits them into
# chunks, embeds the chunks, and saves a FAISS index in a folder called faiss_index.
# CareerAgent.py loads that folder when the app starts.

import os
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

DOCS_FOLDER = "rag_docs"
INDEX_FOLDER = "faiss_index"


def load_documents(folder):
    """Read every supported file in the folder (and its subfolders) into Documents."""
    docs = []
    for root, _, files in os.walk(folder):
        for name in sorted(files):
            path = os.path.join(root, name)
            ext = os.path.splitext(name)[1].lower()
            try:
                if ext in (".txt", ".md"):
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                elif ext == ".pdf":
                    reader = PdfReader(path)
                    text = "\n".join((page.extract_text() or "") for page in reader.pages)
                else:
                    print("Skipping (unsupported type):", path)
                    continue
            except Exception as e:
                print("Could not read", path, "-", e)
                continue

            if not text.strip():
                print("Skipping (no text found):", path)
                continue

            docs.append(Document(page_content=text, metadata={"source": name}))
            print("Loaded:", path)
    return docs


def main():
    if not os.path.isdir(DOCS_FOLDER):
        print(f"Create a folder called '{DOCS_FOLDER}' next to this file and put your documents in it.")
        return

    docs = load_documents(DOCS_FOLDER)
    if not docs:
        print("No documents were loaded. Add .txt, .md, or .pdf files to", DOCS_FOLDER)
        return

    # split into overlapping chunks so each one is small enough to be retrieved precisely
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    print(f"\n{len(docs)} documents -> {len(chunks)} chunks")

    # embed the chunks and save the index
    vectorstore = FAISS.from_documents(chunks, OpenAIEmbeddings())
    vectorstore.save_local(INDEX_FOLDER)
    print(f"Saved the index to '{INDEX_FOLDER}'. Restart the app to use it.")


if __name__ == "__main__":
    main()