import os

import whisper
import json


def transcribe_audio(audio_path, model_size="base", output_dir="data/"):
    """
    Transcribes an audio file using OpenAI Whisper.
    
    Args:
        audio_path: Path to the .wav or .mp3 file
        model_size: Whisper model size ("tiny", "base", "small", etc.)
        output_dir: Where to save the transcript files
    
    Returns:
        The full transcript as a string
    """
    
    # Check that the audio file exists 
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found at {audio_path}")
        return None
    
    print(f"Loading Whisper '{model_size}' model...")
    # This downloads the model the first time (only once)
    model = whisper.load_model(model_size)
    
    print(f"Transcribing: {audio_path}")
    print("This may take a moment depending on audio length...")
    
    # Run transcription 
    # verbose=False means it won't print every word as it goes
    result = model.transcribe(audio_path,task="translate", verbose=False)
    
    # Understand what 'result' contains 
    # result is a dictionary with:
    #   result["text"]     → the full transcript as one big string
    #   result["segments"] → list of chunks, each with start time, end time, and text
    #   result["language"] → detected language
    
    full_text = result["text"]
    segments = result["segments"]
    language = result["language"]
    
    print(f"\nDetected language: {language}")
    print(f"Total segments: {len(segments)}")
    print(f"\nFirst 200 characters of transcript:\n{full_text[:200]}...")
    
    # Save the plain text transcript 
    txt_path = os.path.join(output_dir, "transcript.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)
    print(f"\nPlain transcript saved to: {txt_path}")
    
    # Save the detailed transcript with timestamps 
    # This JSON file stores each segment with its start/end time
    # We'll use this later for precise video search!
    segments_path = os.path.join(output_dir, "transcript_segments.json")
    
    # We only keep the fields we care about (cleaner data)
    clean_segments = []
    for seg in segments:
        clean_segments.append({
            "id": seg["id"],
            "start": round(seg["start"], 2),   # time in seconds
            "end": round(seg["end"], 2),
            "text": seg["text"].strip()
        })
    
    with open(segments_path, "w", encoding="utf-8") as f:
        json.dump(clean_segments, f, indent=2, ensure_ascii=False)
    print(f"Timestamped transcript saved to: {segments_path}")
    
    return full_text


# Run this script directly 
if __name__ == "__main__":
    audio_file = "data/audio/sample.mp3"   # adjust if your filename is different
    transcribe_audio(audio_file, model_size="base", output_dir="data/transcripts")