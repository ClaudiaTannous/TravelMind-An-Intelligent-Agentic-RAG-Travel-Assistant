import faiss
import numpy as np
from pathlib import Path

from src.preprocessing import load_data, preprocess_documents
from src.embeddings import load_embedding_model


# Project configuration
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = BASE_DIR / "vectorstore"


def load_embeddings():
    """Load previously generated document embeddings."""

    embeddings = np.load(VECTOR_DIR / "embeddings.npy")

    return embeddings.astype("float32")


def build_faiss_index(embeddings):
    """Create a FAISS index using inner product similarity."""

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


def save_index(index):
    """Save the FAISS index to disk."""

    faiss.write_index(
        index,
        str(VECTOR_DIR / "faiss.index")
    )

    print("FAISS index saved successfully!")


def load_index():
    """Load an existing FAISS index."""

    return faiss.read_index(
        str(VECTOR_DIR / "faiss.index")
    )


def search(query, model, index, documents, top_k=5, city=None):
    """Retrieve relevant documents using semantic similarity."""

    # Convert query into a normalized embedding
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    # Search the index
    search_k = index.ntotal if city else min(top_k, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        search_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        document = documents[idx]

        # Optional city filtering
        if city:
            if document.metadata["city"].lower() != city.lower():
                continue

        results.append({
            "id": document.metadata["id"],
            "name": document.metadata["name"],
            "city": document.metadata["city"],
            "category": document.metadata["category"],
            "indoor_outdoor": document.metadata["indoor_outdoor"],
            "description": document.page_content,
            "source": document.metadata["source"],
            "score": float(score)
        })

        if len(results) == top_k:
            break

    return results


if __name__ == "__main__":

    # Load documents
    data = load_data()
    documents = preprocess_documents(data)

    # Load embeddings
    embeddings = load_embeddings()

    # Verify document alignment
    saved_ids = np.load(VECTOR_DIR / "document_ids.npy")
    current_ids = [doc.metadata["id"] for doc in documents]

    if saved_ids.tolist() != current_ids:
        raise ValueError(
            "Dataset changed. Regenerate embeddings first."
        )

    # Build and save FAISS index
    index = build_faiss_index(embeddings)
    save_index(index)

    print("\n========== FAISS INDEX ==========")
    print(f"Total vectors: {index.ntotal}")
    print(f"Vector dimensions: {index.d}")

    # Load embedding model
    model = load_embedding_model()

    # Test semantic search
    query = "Where can I see famous paintings in Paris?"

    results = search(
        query=query,
        model=model,
        index=index,
        documents=documents,
        top_k=5,
        city="Paris"
    )

    print("\n========== SEARCH RESULTS ==========")
    print(f"Query: {query}")

    for rank, result in enumerate(results, start=1):

        print(f"\nRank {rank}")
        print(f"Name: {result['name']}")
        print(f"City: {result['city']}")
        print(f"Category: {result['category']}")
        print(f"Similarity Score: {result['score']:.4f}")
        print(f"Description: {result['description']}")
        print(f"Source: {result['source']}")