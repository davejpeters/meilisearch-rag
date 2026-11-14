import argparse
import meilisearch
import requests
import sh
import urllib3
from openai import OpenAI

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
MEILI_URL = "https://search.omarchy/"
MEILI_MASTER_KEY = pw(
    "show", "meilisearch/admin_apikey"
).strip()  # Use the Default Admin API Key
OPENAI_API_KEY = pw("show", "openai/apikey").strip()
INDEX_NAME = "knowledge_base"
CHAT_MODEL = "gpt-4o-mini"

meili_client = meilisearch.Client(MEILI_URL, MEILI_MASTER_KEY or None)
openai_client = OpenAI(api_key=OPENAI_API_KEY)


def list_sources() -> list[str]:
    index = meili_client.index(INDEX_NAME)
    results = index.search("", {"facets": ["source"], "limit": 0})
    return sorted(results.get("facetDistribution", {}).get("source", {}))


def retrieve_context(
    question: str, top_k: int = 5, source_filter: str = None
) -> list[dict]:
    """Runs a hybrid search in Meilisearch to fetch relevant chunks."""
    index = meili_client.index(INDEX_NAME)

    search_params = {
        "limit": top_k,
        "hybrid": {
            "embedder": "openai",
            "semanticRatio": 0.7,  # 70% AI semantic meaning, 30% exact keyword match
        },
    }

    # Optional: Restrict search to a specific book or file
    if source_filter:
        search_params["filter"] = f'source = "{source_filter}"'

    results = index.search(question, search_params)
    return results.get("hits", [])


def ask_knowledge_base(question: str, source_filter: str = None, top_k: int = 5):
    """Retrieves context from Meilisearch and generates a cited answer."""
    hits = retrieve_context(question, top_k=top_k, source_filter=source_filter)

    if not hits:
        print("No relevant information found in the knowledge base.")
        return

    # Format the retrieved chunks with source metadata for the LLM
    context_blocks = []
    for i, hit in enumerate(hits, start=1):
        source = hit.get("source", "Unknown")
        section = hit.get("section", "Unknown")
        content = hit.get("content", "")
        context_blocks.append(f"[{i}] Source: {source} ({section})\n{content}")

    formatted_context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a helpful research assistant. Answer the user's question using ONLY "
        "the provided context excerpts below. Always cite your sources inline using the "
        "exact document name and section/page (e.g., [Clean Code.epub, Chapter 1]). "
        "If the context does not contain the answer, say you do not have enough information."
    )

    user_prompt = f"Context:\n{formatted_context}\n\nQuestion: {question}"

    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,  # Low temperature keeps answers factual and grounded
    )

    print("\n--- ANSWER ---")
    print(response.choices[0].message.content)

    print("\n--- SOURCES RETRIEVED ---")
    for hit in hits:
        print(f"- {hit['source']} ({hit['section']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ask a question against your Meilisearch knowledge base."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Question to ask (quote it if you want to preserve exact spacing).",
    )
    parser.add_argument(
        "--source",
        help="Restrict results to a source filename, e.g. 'Clean Code.epub'.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (default: 5).",
    )
    parser.add_argument(
        "--list-sources",
        action="store_true",
        help="List source filenames in the knowledge base.",
    )

    args = parser.parse_args()

    if args.list_sources:
        sources = list_sources()
        if sources:
            print("Available sources:\n")
            print("\n".join(sources))
        else:
            print("No sources found.")
    elif args.question:
        ask_knowledge_base(
            " ".join(args.question),
            source_filter=args.source,
            top_k=args.top_k,
        )
    else:
        parser.error("Provide a question or use --list-sources.")
