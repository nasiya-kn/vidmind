import os
os.environ["TRANSFORMERS_OFFLINE"] = "0"
os.environ["HF_DATASETS_OFFLINE"] = "0"
os.environ["HF_HUB_OFFLINE"] = "0"

import streamlit as st
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import json
import tempfile

load_dotenv()
from scripts.youtube import download_youtube_audio, is_youtube_url
from scripts.chunk_text import chunk_text, chunk_segments, save_chunks, format_time
from scripts.extract_audio import extract_audio
from scripts.transcribe import transcribe_audio
from scripts.embed_chunks import create_embeddings, save_embeddings
from scripts.vector_store import build_faiss_index, save_faiss_index
from scripts.qa_pipeline import retrieve_relevant_chunks, generate_answer

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VidMind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, .stApp {
    background-color: #080C14 !important;
    color: #E2E8F0;
    font-family: 'DM Sans', sans-serif;
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }
section[data-testid="stSidebar"] { display: none; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #0D1117; }
::-webkit-scrollbar-thumb { background: #00F5C4; border-radius: 2px; }

/* ── Top Nav Bar ── */
.nav-bar {
    position: fixed; top: 0; left: 0; right: 0; z-index: 999;
    height: 56px;
    background: rgba(8, 12, 20, 0.92);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(0, 245, 196, 0.15);
    display: flex; align-items: center;
    padding: 0 32px;
    gap: 12px;
}

.nav-logo {
    font-family: 'Space Mono', monospace;
    font-size: 18px;
    font-weight: 700;
    color: #00F5C4;
    letter-spacing: -0.5px;
}

.nav-tag {
    font-size: 10px;
    font-family: 'Space Mono', monospace;
    color: #475569;
    background: rgba(0,245,196,0.07);
    border: 1px solid rgba(0,245,196,0.15);
    padding: 2px 8px;
    border-radius: 4px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.nav-status {
    margin-left: auto;
    display: flex; align-items: center; gap: 6px;
    font-size: 12px;
    color: #64748B;
    font-family: 'Space Mono', monospace;
}

.status-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #00F5C4;
    box-shadow: 0 0 8px #00F5C4;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

/* ── Main Layout ── */
.main-wrapper {
    margin-top: 56px;
    min-height: calc(100vh - 56px);
    display: grid;
    grid-template-columns: 320px 1fr;
    grid-template-rows: 1fr;
}

/* ── Left Panel ── */
.left-panel {
    background: #0D1117;
    border-right: 1px solid rgba(255,255,255,0.06);
    padding: 28px 20px;
    display: flex;
    flex-direction: column;
    gap: 20px;
    min-height: calc(100vh - 56px);
}

.panel-label {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    color: #475569;
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* ── Upload Zone ── */
.upload-zone {
    border: 1.5px dashed rgba(0, 245, 196, 0.25);
    border-radius: 10px;
    padding: 20px;
    text-align: center;
    background: rgba(0, 245, 196, 0.02);
    transition: all 0.2s;
}

.upload-zone:hover {
    border-color: rgba(0, 245, 196, 0.5);
    background: rgba(0, 245, 196, 0.04);
}

/* ── Status Card ── */
.status-card {
    background: #131921;
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 16px;
}

.status-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 13px;
    color: #94A3B8;
}

.status-row:last-child { border-bottom: none; }

.step-icon {
    width: 24px; height: 24px;
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    flex-shrink: 0;
}

.step-pending { background: rgba(255,255,255,0.05); color: #475569; }
.step-active  { background: rgba(0,245,196,0.15); color: #00F5C4; }
.step-done    { background: rgba(0,245,196,0.2); color: #00F5C4; }

/* ── Right Panel ── */
.right-panel {
    padding: 28px 32px;
    display: flex;
    flex-direction: column;
    gap: 24px;
}

/* ── Hero ── */
.hero {
    padding: 32px 0 8px;
}

.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 42px;
    font-weight: 700;
    color: #F1F5F9;
    line-height: 1.1;
    letter-spacing: -1px;
}

.hero-title span { color: #00F5C4; }

.hero-sub {
    margin-top: 10px;
    font-size: 15px;
    color: #64748B;
    font-weight: 300;
    max-width: 480px;
    line-height: 1.6;
}

/* ── Metric Cards ── */
.metrics-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
}

.metric-card {
    background: #0D1117;
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
}

.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #00F5C4, transparent);
}

.metric-val {
    font-family: 'Space Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: #00F5C4;
    line-height: 1;
}

.metric-label {
    font-size: 12px;
    color: #475569;
    margin-top: 4px;
    letter-spacing: 0.5px;
}

/* ── Q&A Panel ── */
.qa-panel {
    background: #0D1117;
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 12px;
    padding: 24px;
    flex: 1;
}

.qa-header {
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    color: #00F5C4;
    letter-spacing: 1px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Answer Card ── */
.answer-card {
    background: linear-gradient(135deg, rgba(0,245,196,0.05), rgba(0,245,196,0.02));
    border: 1px solid rgba(0,245,196,0.2);
    border-radius: 10px;
    padding: 20px;
    margin-top: 16px;
    position: relative;
}

.answer-card::before {
    content: 'ANSWER';
    position: absolute;
    top: -8px; left: 16px;
    font-family: 'Space Mono', monospace;
    font-size: 9px;
    letter-spacing: 2px;
    color: #00F5C4;
    background: #0D1117;
    padding: 0 6px;
}

.answer-text {
    font-size: 14px;
    color: #CBD5E1;
    line-height: 1.7;
}

/* ── Source Chips ── */
.source-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 4px 10px;
    font-size: 11px;
    color: #64748B;
    font-family: 'Space Mono', monospace;
    margin: 4px 2px;
}

/* ── Ready Banner ── */
.ready-banner {
    background: linear-gradient(135deg, rgba(0,245,196,0.08), rgba(0,245,196,0.03));
    border: 1px solid rgba(0,245,196,0.25);
    border-radius: 10px;
    padding: 14px 18px;
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 13px;
    color: #94A3B8;
}

.ready-dot {
    width: 8px; height: 8px;
    background: #00F5C4;
    border-radius: 50%;
    box-shadow: 0 0 12px #00F5C4;
    flex-shrink: 0;
}

/* ── Streamlit widget overrides ── */
div[data-testid="stFileUploader"] {
    background: transparent !important;
}

div[data-testid="stFileUploader"] > div {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}

.stButton > button {
    background: linear-gradient(135deg, #00F5C4, #00C9A7) !important;
    color: #080C14 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    padding: 10px 20px !important;
    width: 100% !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(0,245,196,0.3) !important;
}

.stButton > button:disabled {
    background: rgba(255,255,255,0.06) !important;
    color: #475569 !important;
    transform: none !important;
    box-shadow: none !important;
}

.stTextInput > div > div > input {
    background: #131921 !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 8px !important;
    color: #E2E8F0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    padding: 12px 16px !important;
    transition: border-color 0.2s !important;
}

.stTextInput > div > div > input:focus {
    border-color: rgba(0,245,196,0.4) !important;
    box-shadow: 0 0 0 2px rgba(0,245,196,0.08) !important;
}

.stTextInput > div > div > input::placeholder {
    color: #475569 !important;
}

/* Progress bar */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #00F5C4, #00C9A7) !important;
    border-radius: 4px !important;
}

.stProgress > div > div > div {
    background: rgba(255,255,255,0.05) !important;
    border-radius: 4px !important;
}

/* Info / Success / Error */
div[data-testid="stInfo"] {
    background: rgba(0,245,196,0.05) !important;
    border: 1px solid rgba(0,245,196,0.2) !important;
    border-radius: 8px !important;
    color: #94A3B8 !important;
}

div[data-testid="stSuccess"] {
    background: rgba(0,245,196,0.08) !important;
    border: 1px solid rgba(0,245,196,0.3) !important;
    border-radius: 8px !important;
    color: #00F5C4 !important;
}

div[data-testid="stError"] {
    background: rgba(239,68,68,0.08) !important;
    border: 1px solid rgba(239,68,68,0.25) !important;
    border-radius: 8px !important;
}

/* Expander */
div[data-testid="stExpander"] {
    background: #131921 !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 8px !important;
}

div[data-testid="stExpander"] summary {
    color: #64748B !important;
    font-size: 12px !important;
    font-family: 'Space Mono', monospace !important;
}

/* Spinner */
.stSpinner > div {
    border-top-color: #00F5C4 !important;
}

/* Label hiding */
div[data-testid="stFileUploader"] label,
div[data-testid="stTextInput"] label {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session State ──────────────────────────────────────────────────────────────
defaults = {
    "pipeline_ready": False,
    "faiss_index": None,
    "chunks": None,
    "model": None,
    "last_video": None,
    "qa_history": [],
    "chunk_count": 0,
    "word_count": 0,
    "video_name": "—",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Nav Bar ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="nav-bar">
    <span class="nav-logo">🧠 VidMind</span>
    <span class="nav-tag">v1.0</span>
    <div class="nav-status">
        <div class="status-dot"></div>
        SYSTEM ONLINE
    </div>
</div>
""", unsafe_allow_html=True)

# ── Two Column Layout ──────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 2.8], gap="small")

# ═══════════════════════════════════════════════════════════════════════════════
# LEFT PANEL
# ═══════════════════════════════════════════════════════════════════════════════
with left_col:
    st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-label">Input Source</div>', unsafe_allow_html=True)

    # Tab selector
    source_tab = st.radio(
        "source",
        ["📁 Upload Video", "▶️ YouTube URL"],
        label_visibility="collapsed",
        horizontal=True
    )

    uploaded_file = None
    youtube_url = None
    video_title = None

    if source_tab == "📁 Upload Video":
        uploaded_file = st.file_uploader(
            "video",
            type=["mp4", "avi", "mov", "mkv"],
            label_visibility="collapsed"
        )

    else:
        youtube_url = st.text_input(
            "url",
            placeholder="https://www.youtube.com/watch?v=...",
            label_visibility="collapsed"
        )

        if youtube_url and not is_youtube_url(youtube_url):
            st.error("Please enter a valid YouTube URL!")
            youtube_url = None

        if youtube_url:
            st.markdown(f"""
            <div style="background:#131921;border:1px solid rgba(0,245,196,0.2);
                        border-radius:8px;padding:12px 14px;margin:8px 0;">
                <div style="font-family:'Space Mono',monospace;font-size:11px;
                            color:#00F5C4;margin-bottom:2px;">URL READY</div>
                <div style="font-size:12px;color:#64748B;
                            white-space:nowrap;overflow:hidden;
                            text-overflow:ellipsis;">{youtube_url}</div>
            </div>
            """, unsafe_allow_html=True)

    if uploaded_file:
        st.markdown(f"""
        <div style="background:#131921;border:1px solid rgba(0,245,196,0.2);
                    border-radius:8px;padding:12px 14px;margin:8px 0;">
            <div style="font-family:'Space Mono',monospace;font-size:11px;
                        color:#00F5C4;margin-bottom:2px;">FILE LOADED</div>
            <div style="font-size:13px;color:#E2E8F0;
                        white-space:nowrap;overflow:hidden;
                        text-overflow:ellipsis;">{uploaded_file.name}</div>
            <div style="font-size:11px;color:#475569;margin-top:2px;">
                {round(uploaded_file.size/1024/1024, 1)} MB
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

    # ── Pipeline Steps Display ──
    st.markdown('<div class="panel-label" style="margin-top:8px;">Pipeline</div>', unsafe_allow_html=True)

    steps = [
        ("01", "Extract Audio"),
        ("02", "Transcribe"),
        ("03", "Chunk Text"),
        ("04", "Embed"),
        ("05", "Build Index"),
        ("06", "Ready"),
    ]

    ready = st.session_state.pipeline_ready
    steps_html = '<div class="status-card">'
    for i, (num, label) in enumerate(steps):
        cls = "step-done" if ready else "step-pending"
        steps_html += f"""
        <div class="status-row">
            <div class="step-icon {cls}">{num}</div>
            <span>{label}</span>
        </div>"""
    steps_html += "</div>"
    st.markdown(steps_html, unsafe_allow_html=True)

    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

    # Determine what source we have
has_input = uploaded_file is not None or (youtube_url and is_youtube_url(youtube_url))
source_key = uploaded_file.name if uploaded_file else youtube_url

if has_input:
    already_done = st.session_state.get("last_video") == source_key

    if already_done:
        st.markdown("""
        <div class="ready-banner">
            <div class="ready-dot"></div>
            Already processed — ready to answer!
        </div>
        """, unsafe_allow_html=True)
        st.session_state.pipeline_ready = True

    else:
        if st.button("▶ PROCESS", key="process_btn"):
            progress = st.progress(0)
            status = st.empty()

            try:
                # ── YouTube Path ──
                if youtube_url:
                    status.info("⬇️ Downloading YouTube audio...")
                    audio_path, video_title, duration = download_youtube_audio(
                        youtube_url,
                        output_dir="data/audio"
                    )
                    if not audio_path:
                        st.error("Failed to download YouTube video!")
                        st.stop()
                    progress.progress(20)
                    source_name = video_title or youtube_url

                # ── Upload Path ──
                else:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    status.info("🎵 Extracting audio...")
                    audio_path = extract_audio(tmp_path, "data/audio/uploaded_audio.wav")
                    os.unlink(tmp_path)
                    progress.progress(20)
                    source_name = uploaded_file.name

                # ── Shared Pipeline ──
                status.info("📝 Transcribing speech...")
                transcript = transcribe_audio(
                    audio_path,
                    model_size="base",
                    output_dir="data/transcripts"
                )
                progress.progress(40)

                status.info("✂️ Chunking text...")
                import json
                with open("data/transcripts/transcript_segments.json", "r") as f:
                    segments = json.load(f)
                chunks = chunk_segments(segments, chunk_size=100, overlap=20)
                save_chunks(chunks, output_dir="data/transcripts")
                progress.progress(60)

                status.info("🔢 Creating embeddings...")
                chunks_emb = create_embeddings(chunks)
                save_embeddings(chunks_emb, output_dir="data/transcripts")
                progress.progress(80)

                status.info("🗄️ Building index...")
                faiss_index, chunks_emb = build_faiss_index(chunks_emb)
                save_faiss_index(faiss_index, output_dir="data/")
                progress.progress(90)

                status.info("🧠 Loading search model...")
                model = SentenceTransformer("all-MiniLM-L6-v2")
                progress.progress(100)

                # Save to session
                st.session_state.faiss_index = faiss_index
                st.session_state.chunks = chunks_emb
                st.session_state.model = model
                st.session_state.pipeline_ready = True
                st.session_state.last_video = source_key
                st.session_state.chunk_count = len(chunks)
                st.session_state.word_count = sum(c["word_count"] for c in chunks)
                st.session_state.video_name = source_name
                st.session_state.qa_history = []

                status.success("✓ Ready to answer questions!")
                st.rerun()

            except Exception as e:
                status.error(f"Error: {str(e)}")

# ═══════════════════════════════════════════════════════════════════════════════
# RIGHT PANEL
# ═══════════════════════════════════════════════════════════════════════════════
with right_col:
    st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)

    # ── Hero ──
    st.markdown("""
    <div class="hero">
        <div class="hero-title">Ask anything about<br>your <span>video.</span></div>
        <div class="hero-sub">
            Upload a video, let VidMind process it, then ask questions
            in plain English and get precise AI-powered answers.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Metrics ──
    chunk_count = st.session_state.chunk_count
    word_count = st.session_state.word_count
    qa_count = len(st.session_state.qa_history)

    st.markdown(f"""
    <div class="metrics-row">
        <div class="metric-card">
            <div class="metric-val">{chunk_count if chunk_count else "—"}</div>
            <div class="metric-label">Text Chunks</div>
        </div>
        <div class="metric-card">
            <div class="metric-val">{word_count if word_count else "—"}</div>
            <div class="metric-label">Words Indexed</div>
        </div>
        <div class="metric-card">
            <div class="metric-val">{qa_count}</div>
            <div class="metric-label">Questions Asked</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:4px"></div>', unsafe_allow_html=True)

    # ── Q&A Panel ──
    st.markdown('<div class="qa-panel">', unsafe_allow_html=True)
    st.markdown("""
    <div class="qa-header">
        <span>◈</span> QUERY INTERFACE
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.pipeline_ready:
        st.markdown("""
        <div style="text-align:center;padding:40px 20px;">
            <div style="font-size:32px;margin-bottom:12px;">⬅</div>
            <div style="font-family:'Space Mono',monospace;font-size:12px;
                        color:#475569;letter-spacing:1px;">
                UPLOAD AND PROCESS A VIDEO TO BEGIN
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        query = st.text_input(
            "query",
            placeholder="What does the speaker say about...",
            label_visibility="collapsed"
        )

        ask_col, clear_col, _ = st.columns([1, 1, 2])
        with ask_col:
            ask_clicked = st.button("⌕ ASK VIDMIND", key="ask_btn")
        with clear_col:
            if st.button("🗑 CLEAR HISTORY", key="clear_btn"):
                st.session_state.qa_history = []
                st.rerun()

        if ask_clicked and query:
            with st.spinner("Searching knowledge base..."):
                relevant = retrieve_relevant_chunks(
                    query,
                    st.session_state.faiss_index,
                    st.session_state.chunks,
                    st.session_state.model,
                    top_k=3
                )
                answer = generate_answer(
                        query, 
                        relevant,
                        conversation_history=st.session_state.qa_history
                        )

            # Save to history
            st.session_state.qa_history.append({
                "q": query, "a": answer, "sources": relevant
            })

        # ── Show Q&A History ──
        if st.session_state.qa_history:
            for item in reversed(st.session_state.qa_history):
                # Question
                st.markdown(f"""
                <div style="background:#131921;border:1px solid rgba(255,255,255,0.06);
                            border-radius:8px;padding:12px 16px;margin:12px 0 0;">
                    <div style="font-family:'Space Mono',monospace;font-size:9px;
                                color:#475569;letter-spacing:2px;margin-bottom:6px;">
                        QUESTION
                    </div>
                    <div style="font-size:14px;color:#E2E8F0;">{item['q']}</div>
                </div>
                """, unsafe_allow_html=True)

                # Answer
                st.markdown(f"""
                <div class="answer-card">
                    <div class="answer-text">{item['a']}</div>
                </div>
                """, unsafe_allow_html=True)

                # Sources
                with st.expander("▸ View source chunks"):
                    for i, chunk in enumerate(item['sources']):
                        # Get timing info if available
                        start = chunk.get('start_fmt', '?')
                        end = chunk.get('end_fmt', '?')

                        st.markdown(f"""
                        <div style="background:#0D1117;border:1px solid
                                    rgba(255,255,255,0.05);border-radius:6px;
                                    padding:12px;margin-bottom:8px;">
                            <div style="display:flex;justify-content:space-between;
                                        align-items:center;margin-bottom:6px;">
                                <div style="font-family:'Space Mono',monospace;
                                            font-size:9px;color:#00F5C4;
                                            letter-spacing:1.5px;">
                                    CHUNK {i+1}
                                </div>
                                <div style="font-family:'Space Mono',monospace;
                                            font-size:10px;color:#475569;
                                            background:rgba(0,245,196,0.08);
                                            border:1px solid rgba(0,245,196,0.15);
                                            padding:2px 8px;border-radius:4px;">
                                    📍 {start} → {end}
                                </div>
                            </div>
                            <div style="font-size:12px;color:#64748B;line-height:1.6;">
                                {chunk if isinstance(chunk, str) else chunk.get('text', chunk)}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:20px;
            font-family:'Space Mono',monospace;
            font-size:10px;color:#1E293B;
            letter-spacing:2px;">
    VIDMIND  •  POWERED BY WHISPER + FAISS + LLAMA
</div>
""", unsafe_allow_html=True)
