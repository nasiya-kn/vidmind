import json
import os

def format_time(seconds):
    """
    Converts seconds to a readable format.
    Example: 93.5 → "1:33"
    """
    seconds = int(seconds)
    minutes = seconds // 60
    secs = seconds % 60
    return f"{minutes}:{secs:02d}"

def chunk_segments(segments, chunk_size=100, overlap=20):
    """
    Creates chunks from timestamped segments,
    preserving start and end times for each chunk.

    Args:
        segments  : list of segments from transcript_segments.json
        chunk_size: number of words per chunk
        overlap   : number of overlapping words between chunks
    
    Returns:
        List of chunks with timing information
    """

    # Flatten all segments into a word list
    # but keep track of which segment each word came from
    all_words = []

    for seg in segments:
        words = seg["text"].split()
        for word in words:
            all_words.append({
                "word": word,
                "start": seg["start"],
                "end": seg["end"]
            })

    print(f"Total words with timestamps: {len(all_words)}")

    # Slide through words and create chunks
    chunks = []
    chunk_id = 0
    i = 0

    while i < len(all_words):
        chunk_words = all_words[i: i + chunk_size]

        # Get the text of this chunk
        text = " ".join([w["word"] for w in chunk_words])

        # Get start time from first word
        # Get end time from last word
        start_time = chunk_words[0]["start"]
        end_time = chunk_words[-1]["end"]

        chunks.append({
            "chunk_id": chunk_id,
            "text": text,
            "word_count": len(chunk_words),
            "start": start_time,
            "end": end_time,
            # Human readable format like "1:23"
            "start_fmt": format_time(start_time),
            "end_fmt": format_time(end_time)
        })

        chunk_id += 1
        i += chunk_size - overlap

    print(f"Total chunks with timestamps: {len(chunks)}")
    return chunks

def chunk_text(text, chunk_size=100, overlap=20):
    """
    Splits a large text into overlapping chunks.

    Args:
        text       : the full transcript string
        chunk_size : number of words per chunk
        overlap    : number of words shared between chunks
    
    Returns:
        List of chunk dictionaries with id and text
    """

    #  Split text into individual words
    words = text.split()
    
    print(f"Total words in transcript: {len(words)}")

    chunks = []
    chunk_id = 0
    i = 0  # this is our position pointer in the word list

    # Slide through the words and create chunks ---
    while i < len(words):

        # Take chunk_size words starting from position i
        chunk_words = words[i : i + chunk_size]

        # Join them back into a string
        chunk_text_str = " ".join(chunk_words)

        # Save the chunk with its id
        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_text_str,
            "word_count": len(chunk_words)
        })

        chunk_id += 1

        # Move forward by (chunk_size - overlap)
        # This is what creates the overlapping effect
        i += chunk_size - overlap

    print(f"Total chunks created: {len(chunks)}")
    return chunks


def save_chunks(chunks, output_dir="data/transcripts"):
    """
    Saves chunks to a JSON file.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "chunks.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"Chunks saved to: {output_path}")
    return output_path


if __name__ == "__main__":

    # Load the transcript 
    transcript_path = "data/transcripts/transcript.txt"

    with open(transcript_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Create chunks
    chunks = chunk_text(text, chunk_size=100, overlap=20)

    # Print first 2 chunks so you can see the result 
    print("\n--- SAMPLE OUTPUT ---")
    for chunk in chunks[:2]:
        print(f"\nChunk {chunk['chunk_id']}:")
        print(f"Word count: {chunk['word_count']}")
        print(f"Text: {chunk['text']}")
        print("-" * 40)

    # Save chunks
    save_chunks(chunks, output_dir="data/transcripts")