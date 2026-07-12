import yt_dlp
from pydub import AudioSegment
import os
from rich import print

DOWNLOAD_DIR = "downloads"
CHUNK_DIR = os.path.join(DOWNLOAD_DIR, "chunks")
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(CHUNK_DIR, exist_ok=True)

def download_audio_from_youtube(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "cookiefile": "/app/cookies.txt",
        "remote_components": ["ejs:github"],
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav"
        }],

        "quiet": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info_dict = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info_dict).replace(".webm", ".wav").replace(".m4a", ".wav")
        print("Returned:", filename)
        print("Exists:", os.path.exists(filename))
        return filename



def convert_to_wav(input_path :str ) -> str:
    """Convert any audio/video file to WAV format with 16kHz sample rate and mono channel."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str , chunk_minutes: int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000  # Convert minutes to milliseconds
    base_name = os.path.splitext(os.path.basename(wav_path))[0]
    chunks = []
    for i , start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start:start + chunk_ms]
        # chunk_path = f"{wav_path}_chunk_{i}.wav"
        # chunk.export(chunk_path, format="wav")
        chunk_path = os.path.join(CHUNK_DIR, f"{base_name}_chunk_{i}.mp3")
        chunk.export(chunk_path, format="mp3", bitrate="64k")
        chunks.append(chunk_path)
    return chunks

def process_input(source: str) -> tuple[str,list[str]]:
    if source.startswith("http") or source.startswith("https"):
        print("YouTube URL detected. Downloading audio...")
        wav_path = download_audio_from_youtube(source)
    else:
        print("Local file detected. Converting to WAV...")
        wav_path = convert_to_wav(source)
    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    return   wav_path , chunks


def cleanup_chunks(chunks: list[str],wav_path: str) -> None:
    """Delete temp chunk files after transcription is done."""
    for path in chunks:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    try:
        os.remove(wav_path)
    except FileNotFoundError:
        pass

    print(f"Cleaned up {len(chunks)} chunk file(s).")

