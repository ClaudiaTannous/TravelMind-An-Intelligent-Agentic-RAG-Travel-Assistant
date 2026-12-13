import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from src.preprocessing import load_data, preprocess_documents


# Project configuration
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = BASE_DIR / "vectorstore"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model():
    """Load the pretrained sentence embedding model."""

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    return model


def generate_embeddings(documents, model):
    """Convert document text into normalized embedding vectors."""

    texts = [doc.page_content for doc in documents]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embeddings.astype("float32")


def save_embeddings(embeddings, documents):
    """Save embeddings and document IDs for future retrieval."""

    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    np.save(VECTOR_DIR / "embeddings.npy", embeddings)

    document_ids = [
        doc.metadata["id"] for doc in documents
    ]

    np.save(VECTOR_DIR / "document_ids.npy", document_ids)

    print("Embeddings saved successfully!")


if __name__ == "__main__":

    # Load and preprocess documents
    data = load_data()
    documents = preprocess_documents(data)

    # Load embedding model
    model = load_embedding_model()

    # Generate embeddings
    embeddings = generate_embeddings(documents, model)

    # Validate embeddings
    assert embeddings.shape == (len(documents), 384)
    assert np.isfinite(embeddings).all()

    # Save embeddings
    save_embeddings(embeddings, documents)

    # Display results
    print("\n========== EMBEDDING RESULTS ==========")

    print(f"Model: {MODEL_NAME}")
    print(f"Number of documents: {len(documents)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Vector dimensions: {embeddings.shape[1]}")

    print("\nFirst attraction:")
    print(documents[0].metadata["name"])

    print("\nFirst 10 embedding values:")
    print(embeddings[0][:10])

    print("\nVector norm:")
    print(np.linalg.norm(embeddings[0]))