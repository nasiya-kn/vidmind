# VidMind

VidMind is an AI powered system that lets you upload any video 
and ask questions about its content — powered by Whisper, FAISS, and LLaMA.

---

## Project Goal
Build an end-to-end pipeline that:
1. Takes a video as input
2. Extracts and transcribes its audio
3. Stores the content intelligently
4. Answers questions about the video using AI

---

## Project Structure
VIDEO RAG/
├── data/
│   ├── audio/          → extracted audio files
│   ├── raw_video/      → input video files
│   └── transcripts/    → transcript text and segments
├── scripts/
│   ├── extract_audio.py → extracts audio from video
│   └── transcribe.py    → transcribes audio to text
├── main.py             → master pipeline
├── README.md           → project documentation
└── requirements.txt    → dependencies

---

## Setup Instructions

### 1. Clone or download the project

### Prerequisites (System Tools)
- Python 3.8 or higher
- ffmpeg → Download from https://ffmpeg.org/download.html
  - Windows: Install via winget or download manually
  - Mac: `brew install ffmpeg`
  - Ubuntu: `sudo apt install ffmpeg`

### 2. Create and activate virtual environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 4. Run the pipeline
```bash
python main.py
```

---

## Daily Progress

### Day 1 — Project Setup
- Created project folder structure
- Set up virtual environment
- Installed dependencies
- Built `extract_audio.py` to extract audio from video using ffmpeg

### Day 2 — Audio Transcription
- Installed OpenAI Whisper
- Built `transcribe.py` to convert audio to text
- Saves both plain transcript and timestamped segments
- Updated `main.py` as master pipeline
- Updated `requirements.txt`

### Day 3 — Text Chunking
- Built `chunk_text.py` to split transcript into overlapping chunks
- Used chunk_size=100 and overlap=20
- Saves chunks to `data/transcripts/chunks.json`
- Updated `main.py` with Step 3

### Day 4 — Embeddings
- Installed sentence-transformers library
- Built `embed_chunks.py` to convert text chunks into vectors
- Used all-MiniLM-L6-v2 model (384 numbers per chunk)
- Saved results to `chunks_with_embeddings.json`
- Updated `main.py` with Step 4

### Day 5 — Vector Database
- Installed faiss-cpu library
- Built `vector_store.py` to store and search vectors
- Created FAISS index from chunk embeddings
- Tested search with a sample question
- Results correctly returned relevant chunks
- Updated `main.py` with Step 5

### Day 6 — Q&A Pipeline
- Installed groq and python-dotenv
- Created .env file to store API key securely
- Created .gitignore to protect sensitive files
- Built `qa_pipeline.py` to answer questions about video
- Connected FAISS search with Groq LLM
- Used llama-3.1-8b-instant model
- Successfully got answers about video content!

### UI Improvement — Streamlit Web App
- Installed Streamlit library
- Built `app.py` as the main web interface
- Users can upload any video file
- Progress bar shows pipeline status
- Question input and answer display
- Run with: streamlit run app.py

### Performance Improvements
- Added audio compression (-ar 16000 -ac 1) for faster transcription
- Added skip reprocessing for already processed videos
- Fixed HuggingFace offline error in app.py
- Fixed ffmpeg overwrite issue with -y flag

---
### Improvement 2 — Timestamp Navigation
- Added `chunk_segments()` function to `chunk_text.py`
- Added `format_time()` helper to convert seconds to readable format
- Updated `app.py` to chunk using timestamped segments
- Updated `retrieve_relevant_chunks()` to return full chunk dictionaries
- Updated `generate_answer()` to handle dictionary chunks
- Each answer now shows exactly where in the video it comes from
- Example: 📍 0:00 → 0:34

### Improvement 3 — Conversation Memory
- Updated `generate_answer()` in `qa_pipeline.py` to accept conversation history
- Full conversation history is now sent to LLM with every question
- AI can now answer follow-up questions with context
- Added Clear History button to reset conversation
- Example: User can ask "Why is that important?" after a previous question

### Improvement 4 — YouTube Link Support
- Installed yt-dlp library
- Created `scripts/youtube.py` to download YouTube audio
- Added URL validator with `is_youtube_url()` function
- Added tabbed input in UI — Upload Video or YouTube URL
- Downloads only audio (faster than full video)
- Same pipeline runs automatically after download

## Tech Stack
| Tool | Purpose |
|---|---|
| Python | Core language |
| ffmpeg | Video/audio processing |
| OpenAI Whisper | Speech to text transcription |

