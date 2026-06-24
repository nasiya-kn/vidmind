# This is the master pipeline for the Video RAG project.

from scripts.extract_audio import extract_audio
from scripts.transcribe import transcribe_audio
from scripts.chunk_text import chunk_text, save_chunks

def run_pipeline(video_path):
    print("="*50)
    print("VIDMIND PIPELINE STARTED")
    print("="*50)

    # Extract Audio from Video 
    print("\n[Step 1] Extracting audio from video...")
    audio_path = extract_audio(
        video_path=video_path,
        output_path="data/audio/sample_audio.wav"
    )
    print(f"Audio saved to: {audio_path}")

    # Transcribe Audio to Text
    print("\n[Step 2] Transcribing audio to text...")
    transcript = transcribe_audio(
        audio_path="data/audio/sample_audio.wav",
        model_size="base",
        output_dir="data/transcripts"
    )
    print("Transcription complete!")

    # Chunk the Transcript 
    print("\n[Step 3] Chunking transcript...")
    chunks = chunk_text(transcript, chunk_size=100, overlap=20)
    save_chunks(chunks, output_dir="data/transcripts")
    print(f"Created {len(chunks)} chunks!")

    from scripts.embed_chunks import load_chunks, create_embeddings, save_embeddings


    # Create Embeddings 
    print("\n[Step 4] Creating embeddings...")
    chunks = load_chunks("data/transcripts/chunks.json")
    chunks_with_embeddings = create_embeddings(chunks)
    save_embeddings(chunks_with_embeddings, output_dir="data/transcripts")
    print(f"Embeddings created successfully!")  

   

    from scripts.vector_store import load_chunks_with_embeddings, build_faiss_index, save_faiss_index


    # Build FAISS Index 
    print("\n[Step 5] Building FAISS index...")
    chunks_with_embeddings = load_chunks_with_embeddings("data/transcripts/chunks_with_embeddings.json")
    faiss_index, chunks_with_embeddings = build_faiss_index(chunks_with_embeddings)
    save_faiss_index(faiss_index, output_dir="data/")
    print("FAISS index built and saved!")

    from scripts.qa_pipeline import load_faiss_index, retrieve_relevant_chunks, generate_answer, ask


    #  Q&A Pipeline 
    print("\n[Step 6] Q&A Pipeline Ready!")
    print("You can now ask questions about your video!")

    print("\n" + "="*50)
    print("PIPELINE FINISHED SUCCESSFULLY")
    print("="*50)

if __name__ == "__main__":
    # Change this to your actual video filename if different
    run_pipeline(video_path="data/raw_video/sample_video.mp4")