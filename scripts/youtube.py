import yt_dlp
import os

def download_youtube_audio(url, output_dir="data/audio"):
    """
    Downloads audio from a YouTube URL using yt-dlp.
    
    Args:
        url        : YouTube video URL
        output_dir : where to save the audio file
    
    Returns:
        path to downloaded audio file
    """

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "youtube_audio.wav")

    # yt-dlp options
    ydl_opts = {
        # Download best quality audio only
        "format": "bestaudio/best",

        # Convert to wav automatically
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
        }],

        # Output path
        "outtmpl": os.path.join(output_dir, "youtube_audio"),

        # Don't print too much output
        "quiet": True,
        "no_warnings": True,
    }

    print(f"Downloading audio from: {url}")

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # Get video info first
            info = ydl.extract_info(url, download=True)
            title = info.get("title", "Unknown")
            duration = info.get("duration", 0)

            print(f"Title: {title}")
            print(f"Duration: {duration // 60}:{duration % 60:02d}")
            print(f"Audio saved to: {output_path}")

            return output_path, title, duration

    except Exception as e:
        print(f"Error downloading video: {e}")
        return None, None, None


def is_youtube_url(text):
    """
    Checks if a given text is a valid YouTube URL.
    
    Args:
        text: string to check
    
    Returns:
        True if it's a YouTube URL, False otherwise
    """
    youtube_domains = [
        "youtube.com/watch",
        "youtu.be/",
        "youtube.com/shorts",
    ]
    return any(domain in text for domain in youtube_domains)


if __name__ == "__main__":
    # Test with a short YouTube video
    url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    audio_path, title, duration = download_youtube_audio(url)
    print(f"Downloaded: {title}")