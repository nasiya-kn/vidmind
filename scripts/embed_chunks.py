import json
import os
from sentence_transformers import SentenceTransformer

def load_chunks(chunks_path="data/transcripts/chunks.json"):
    """
    Loads chunks from the JSON file we created in Day 3.
    """
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    print(f"Loaded {len(chunks)} chunks from {chunks_path}")
    return chunks


def create_embeddings(chunks, model_name="all-MiniLM-L6-v2"):
    """
    Converts each chunk's text into a vector (embedding).

    Args:
        chunks     : list of chunk dictionaries from Day 3
        model_name : which sentence transformer model to use
    
    Returns:
        chunks with embeddings added to each one
    """

    print(f"Loading embedding model: {model_name}")
    print("(This downloads the model first time only...)")
    
    # Load the model
    model = SentenceTransformer(model_name)
    
    # Extract just the text from each chunk
    # We need a plain list of strings to pass to the model
    texts = [chunk["text"] for chunk in chunks]
    
    print(f"Creating embeddings for {len(texts)} chunks...")
    
    # Create embeddings for all chunks at once 
    # encode() takes a list of strings and returns a list of vectors
    embeddings = model.encode(texts, show_progress_bar=True)
    
    # Add embedding to each chunk 
    for i, chunk in enumerate(chunks):
        # Convert numpy array to regular Python list for JSON saving
        chunk["embedding"] = embeddings[i].tolist()
    
    print(f"\nEmbedding size: {len(chunks[0]['embedding'])} numbers per chunk")
    print("Embeddings created successfully!")
    
    return chunks


def save_embeddings(chunks, output_dir="data/transcripts"):
    """
    Saves chunks with their embeddings to a JSON file.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "chunks_with_embeddings.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"Saved to: {output_path}")
    return output_path


if __name__ == "__main__":

    # Step 1: Load chunks 
    chunks = load_chunks("data/transcripts/chunks.json")

    # Step 2: Create embeddings 
    chunks_with_embeddings = create_embeddings(chunks)

    # Step 3: Preview first chunk 
    print("\n--- SAMPLE OUTPUT ---")
    first_chunk = chunks_with_embeddings[0]
    print(f"Chunk ID: {first_chunk['chunk_id']}")
    print(f"Text: {first_chunk['text'][:100]}...")
    print(f"Embedding (first 5 numbers): {first_chunk['embedding'][:5]}")
    print(f"Total embedding size: {len(first_chunk['embedding'])}")

    # Step 4: Save 
    save_embeddings(chunks_with_embeddings, output_dir="data/transcripts")