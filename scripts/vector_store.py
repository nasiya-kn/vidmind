import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


def load_chunks_with_embeddings(path="data/transcripts/chunks_with_embeddings.json"):
    """
    Loads chunks that already have embeddings attached.
    """
    with open(path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    print(f"Loaded {len(chunks)} chunks with embeddings")
    return chunks


def build_faiss_index(chunks):
    """
    Builds a FAISS index from chunk embeddings.
    Think of this as organizing all vectors into a 
    searchable filing system.

    Args:
        chunks: list of chunks with embeddings
    
    Returns:
        faiss_index : the searchable index
        chunks      : original chunks (needed to retrieve text later)
    """

    # Extract embeddings into a numpy array 
    # FAISS needs vectors in a specific format: numpy float32 array
    embeddings = np.array(
        [chunk["embedding"] for chunk in chunks], 
        dtype=np.float32
    )
    
    print(f"Embeddings shape: {embeddings.shape}")
    # This will print something like (10, 384)
    # meaning 10 chunks, each with 384 numbers

    # Get the vector size 
    # dimension = how many numbers per vector (384 in our case)
    dimension = embeddings.shape[1]

    # Create the FAISS index 
    # IndexFlatL2 means: store vectors and search using L2 distance
    # L2 distance is a way to measure how far apart two vectors are
    # smaller distance = more similar
    faiss_index = faiss.IndexFlatL2(dimension)

    # Add all vectors to the index 
    faiss_index.add(embeddings)
    
    print(f"FAISS index built with {faiss_index.ntotal} vectors")
    return faiss_index, chunks


def search(query, faiss_index, chunks, model, top_k=3):
    """
    Searches for the most relevant chunks for a given question.

    Args:
        query      : the user's question as a string
        faiss_index: the FAISS index we built
        chunks     : original chunks to retrieve text from
        model      : the embedding model (same one used in Day 4)
        top_k      : how many results to return
    
    Returns:
        list of most relevant chunks
    """

    # Convert question to vector 
    print(f"\nSearching for: '{query}'")
    query_vector = model.encode([query])
    query_vector = np.array(query_vector, dtype=np.float32)

    #  Search the FAISS index 
    # D = distances (how similar each result is)
    # I = indices (which chunks were found)
    D, I = faiss_index.search(query_vector, top_k)

    #  Retrieve the actual chunks 
    results = []
    for i, idx in enumerate(I[0]):
        chunk = chunks[idx]
        results.append({
            "rank": i + 1,
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "distance": round(float(D[0][i]), 4)
            # smaller distance = more relevant
        })

    return results


def save_faiss_index(faiss_index, output_dir="data/"):
    """
    Saves the FAISS index to disk so we don't 
    have to rebuild it every time.
    """
    os.makedirs(output_dir, exist_ok=True)
    index_path = os.path.join(output_dir, "faiss_index.bin")
    faiss.write_index(faiss_index, index_path)
    print(f"FAISS index saved to: {index_path}")
    return index_path


if __name__ == "__main__":

    # Step 1: Load chunks with embeddings 
    chunks = load_chunks_with_embeddings()

    # Step 2: Build FAISS index 
    faiss_index, chunks = build_faiss_index(chunks)

    # Step 3: Save index 
    save_faiss_index(faiss_index, output_dir="data/")

    # Step 4: Load embedding model for search 
    print("\nLoading embedding model for search...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Step 5: Test search with a sample question 
    query = "What does the speaker say about making your bed?"
    results = search(query, faiss_index, chunks, model, top_k=3)

    # Step 6: Print results 
    print("\n--- SEARCH RESULTS ---")
    for result in results:
        print(f"\nRank {result['rank']}:")
        print(f"Chunk ID : {result['chunk_id']}")
        print(f"Distance : {result['distance']}")
        print(f"Text     : {result['text'][:150]}...")
        print("-" * 40)