import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def load_faiss_index(index_path="data/faiss_index.bin"):
    """
    Loads the FAISS index we built in Day 5.
    """
    faiss_index = faiss.read_index(index_path)
    print(f"FAISS index loaded with {faiss_index.ntotal} vectors")
    return faiss_index


def load_chunks(chunks_path="data/transcripts/chunks_with_embeddings.json"):
    """
    Loads chunks with embeddings.
    """
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")
    return chunks

def retrieve_relevant_chunks(query, faiss_index, chunks, model, top_k=3):
    query_vector = model.encode([query])
    query_vector = np.array(query_vector, dtype=np.float32)
    D, I = faiss_index.search(query_vector, top_k)

    # NEW - returns full chunk dictionaries with timestamps!
    relevant_chunks = []
    for idx in I[0]:
        relevant_chunks.append(chunks[idx])
    return relevant_chunks


def generate_answer(query, relevant_chunks, conversation_history=None):
    """
    Sends question + relevant chunks + conversation history to LLM.
    
    Args:
        query                : current question from user
        relevant_chunks      : relevant chunks from FAISS search
        conversation_history : list of previous messages (optional)
    
    Returns:
        AI generated answer as string
    """

    # Build context from relevant chunks 
    context = "\n\n".join([
        f"Chunk {i+1}:\n{chunk['text'] if isinstance(chunk, dict) else chunk}"
        for i, chunk in enumerate(relevant_chunks)
    ])

    #  Build system message 
    # This tells the AI its role and gives it the video context
    system_message = f"""You are VidMind, a helpful AI assistant that answers 
questions based on video transcript content.

Here are the relevant parts of the transcript:

{context}

Rules:
- Answer based on the transcript above
- If answer is not in transcript, say "I couldn't find that in the video"
- Keep answers clear and concise
- Remember the conversation history when answering follow-up questions
"""

    # Build messages list 
    # This is where conversation memory happens!
    messages = [{"role": "system", "content": system_message}]

    # Add previous conversation turns if they exist
    if conversation_history:
        for turn in conversation_history:
            messages.append({"role": "user",      "content": turn["q"]})
            messages.append({"role": "assistant",  "content": turn["a"]})

    # Add current question at the end
    messages.append({"role": "user", "content": query})

    # Call Groq API 
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.3,
    )

    answer = response.choices[0].message.content
    return answer


def ask(query, faiss_index, chunks, model):
    """
    Main function — takes a question and returns an answer.
    This connects RETRIEVAL + GENERATION together.
    """
    print(f"\n{'='*50}")
    print(f"Question: {query}")
    print(f"{'='*50}")

    # Retrieve relevant chunks
    print("\nSearching for relevant chunks...")
    relevant_chunks = retrieve_relevant_chunks(
        query, faiss_index, chunks, model, top_k=3
    )
    print(f"Found {len(relevant_chunks)} relevant chunks")

    # Generate answer
    print("Generating answer...")
    answer = generate_answer(query, relevant_chunks)

    print(f"\nAnswer:\n{answer}")
    print(f"{'='*50}\n")

    return answer


if __name__ == "__main__":

    # Load everything 
    print("Loading components...")
    faiss_index = load_faiss_index("data/faiss_index.bin")
    chunks = load_chunks("data/transcripts/chunks_with_embeddings.json")
    #model = SentenceTransformer("all-MiniLM-L6-v2")
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Ask questions! 
    questions = [
        "What does the speaker say about making your bed?",
        "What is the speaker's background?",
        "What lesson does the speaker teach about small tasks?"
    ]

    for question in questions:
        ask(question, faiss_index, chunks, model)