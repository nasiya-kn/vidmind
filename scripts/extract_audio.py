import os
import subprocess

FFMPEG_PATH = r"C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg.Essentials_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1-essentials_build\bin\ffmpeg.exe"

def extract_audio(video_path, output_path):
    """
    Extracts audio from a video file using ffmpeg.
    """

    command = [
        FFMPEG_PATH,
        "-y",
        "-i", video_path,
        "-ar", "16000",    # ← reduce sample rate to 16kHz
        "-ac", "1",        # ← convert to mono (1 channel)
        "-q:a", "0",
        "-map", "a",
        output_path
    ]

    try:
        subprocess.run(command,
                        check=True,
                        stdout=subprocess.DEVNULL,  # hide ffmpeg output
                        stderr=subprocess.DEVNULL )  # hide ffmpeg logs
        print(f"Audio extracted successfully: {output_path}")
        return output_path 

    except subprocess.CalledProcessError as e:
        print("Error during audio extraction:", e)
        return None 


if __name__ == "__main__":
    video_name = "sample.mp4"

    video_file = f"data/raw_video/{video_name}"
    audio_file = f"data/audio/{video_name.replace('.mp4', '.wav')}"

    extract_audio(video_file, audio_file)