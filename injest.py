import argparse
import hashlib
import os
import re
from pathlib import Path

import ebooklib
import meilisearch
import pymupdf
import requests
import sh
import urllib3
from bs4 import BeautifulSoup
from ebooklib import epub

# Suppress insecure HTTPS warnings if desired
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# --- BYPASS SSL FOR LOCAL DOMAIN ---
# Create a custom session for requests that ignores SSL certificate validation
session = requests.Session()
session.verify = False  # Disable SSL verification for https://search.omarchy


# Override the default HTTP client used by the Meilisearch python client
class CustomHttpClient:
    def __init__(self, base_url, api_key=None, timeout=None):
        self.base_url = base_url
        self.headers = {}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        # You can also pass timeout if needed

    # The Meilisearch client expects a specific interface, but it's easier
    # to just use requests directly via a custom patch or monkey-patching requests.


pw = sh.Command("pass")

# --- CONFIGURATION ---
MEILI_URL = "https://search.omarchy"
MEILI_MASTER_KEY = pw(
    "show", "meilisearch/admin_apikey"
).strip()  # Use the Default Admin API Key
OPENAI_API_KEY = pw("show", "openai/apikey").strip()
INDEX_NAME = "knowledge_base"
# DOCS_FOLDER = "/path/to/files/"  # Folder containing your PDF, EPUB, and MD files

CHUNK_SIZE = 1500  # Characters per chunk (~300-400 words)
CHUNK_OVERLAP = 200  # Overlapping characters to preserve context between chunks


def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Splits clean text into overlapping chunks."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def extract_pdf(file_path: Path) -> list[dict]:
    """Extracts text page-by-page from a PDF and chunks it."""
    docs = []
    with pymupdf.open(file_path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text()
            for idx, chunk in enumerate(chunk_text(text)):
                doc_id = hashlib.md5(
                    f"{file_path.name}-p{page_num}-{idx}".encode()
                ).hexdigest()
                docs.append(
                    {
                        "id": doc_id,
                        "source": file_path.name,
                        "section": f"Page {page_num}",
                        "content": chunk,
                    }
                )
    return docs


def extract_epub(file_path: Path) -> list[dict]:
    """Extracts text chapter-by-chapter from an EPUB and chunks it."""
    docs = []
    book = epub.read_epub(str(file_path))
    chapter_num = 0

    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            chapter_num += 1
            soup = BeautifulSoup(item.get_content(), "html.parser")
            text = soup.get_text(separator=" ")
            title = (
                soup.title.string.strip()
                if soup.title and soup.title.string
                else f"Section {chapter_num}"
            )

            for idx, chunk in enumerate(chunk_text(text)):
                doc_id = hashlib.md5(
                    f"{file_path.name}-c{chapter_num}-{idx}".encode()
                ).hexdigest()
                docs.append(
                    {
                        "id": doc_id,
                        "source": file_path.name,
                        "section": title,
                        "content": chunk,
                    }
                )
    return docs


def extract_markdown(file_path: Path) -> list[dict]:
    """Extracts text from a Markdown file and chunks it."""
    docs = []
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    for idx, chunk in enumerate(chunk_text(text)):
        doc_id = hashlib.md5(f"{file_path.name}-{idx}".encode()).hexdigest()
        docs.append(
            {
                "id": doc_id,
                "source": file_path.name,
                "section": "Markdown Document",
                "content": chunk,
            }
        )
    return docs


def setup_meilisearch(client: meilisearch.Client, index_name: str):
    """Creates the index and configures the OpenAI embedder."""
    index = client.index(index_name)

    # Configure OpenAI embedder for automatic vectorization
    index.update_embedders(
        {
            "openai": {
                "source": "openAi",
                "model": "text-embedding-3-small",
                "apiKey": OPENAI_API_KEY,
                "documentTemplate": "Source: {{doc.source}} | Section: {{doc.section}} | Content: {{doc.content}}",
            }
        }
    )

    # Allow filtering by source filename later
    index.update_filterable_attributes(["source"])
    return index


def main(docs_folder: Path, index_name: str):
    folder = docs_folder.expanduser()
    if not folder.exists():
        folder.mkdir(parents=True)
        print(
            f"Created '{folder}'. Add your PDF, EPUB, or MD files there and run again."
        )
        return

    client = meilisearch.Client(
        MEILI_URL,
        MEILI_MASTER_KEY or None,
    )
    print("Configuring Meilisearch index and OpenAI embedder...")
    index = setup_meilisearch(client, index_name)

    all_documents = []
    for file_path in folder.rglob("*"):
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            print(f"Parsing PDF: {file_path.name}")
            all_documents.extend(extract_pdf(file_path))
        elif ext == ".epub":
            print(f"Parsing EPUB: {file_path.name}")
            all_documents.extend(extract_epub(file_path))
        elif ext == ".md":
            print(f"Parsing Markdown: {file_path.name}")
            all_documents.extend(extract_markdown(file_path))

    if not all_documents:
        print("No supported files (.pdf, .epub, .md) found.")
        return

    print(f"Uploading {len(all_documents)} chunks to Meilisearch...")
    # Upload in batches of 500 to keep payloads fast and clean
    batch_size = 500
    for i in range(0, len(all_documents), batch_size):
        batch = all_documents[i : i + batch_size]
        task = index.add_documents(batch)
        print(f"Queued batch {i // batch_size + 1} (Task UID: {task.task_uid})")

    print("Done! Meilisearch is now generating embeddings in the background.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Index PDF, EPUB, and Markdown files in Meilisearch."
    )
    parser.add_argument(
        "docs_folder",
        type=Path,
        help="Folder containing files to index.",
    )
    parser.add_argument(
        "--index",
        default=INDEX_NAME,
        help=f"Meilisearch index to use (default: {INDEX_NAME}).",
    )
    args = parser.parse_args()
    main(args.docs_folder, args.index)
