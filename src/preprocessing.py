import json
import re
from pathlib import Path
from langchain_core.documents import Document


# Define the dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "attractions.json"


def load_data():
    """Load the attractions dataset from the JSON file."""

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


def clean_text(text):
    """Remove unnecessary whitespace while preserving meaning."""

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_documents(data):
    """Convert attraction records into LangChain documents."""

    documents = []
    seen_ids = set()

    for attraction in data:

        # Remove duplicate IDs
        if attraction["id"] in seen_ids:
            continue

        seen_ids.add(attraction["id"])

        # Prepare the searchable text
        text = clean_text(attraction["search_text"])

        if not text:
            continue

        # Preserve metadata for filtering and citations
        metadata = {
            "id": attraction["id"],
            "name": attraction["name"],
            "city": attraction["city"],
            "country": attraction["country"],
            "category": attraction["category"],
            "indoor_outdoor": attraction["indoor_outdoor"],
            "source": attraction["source"],
            "currency": attraction["currency"]
        }

        document = Document(
            page_content=text,
            metadata=metadata
        )

        documents.append(document)

    return documents


if __name__ == "__main__":

    data = load_data()
    documents = preprocess_documents(data)

    print("========== PREPROCESSING RESULTS ==========")
    print(f"Original records: {len(data)}")
    print(f"Processed documents: {len(documents)}")
    print(f"Removed records: {len(data) - len(documents)}")

    print("\n========== SAMPLE DOCUMENT ==========")
    print(documents[0].page_content)

    print("\n========== SAMPLE METADATA ==========")
    print(documents[0].metadata)