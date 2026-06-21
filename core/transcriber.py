import os
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
load_dotenv()

WHISPER_API_URL = os.getenv("WHISPER_API_URL")
MAX_WORKERS = 3  # 3 parallel uploads → GPU queues them


def transcribe_chunk(chunk_path: str, translate: bool = True) -> str:
    ext = os.path.splitext(chunk_path)[-1]  # .mp3 or .wav
    mime = "audio/mpeg" if ext == ".mp3" else "audio/wav"

    with open(chunk_path, "rb") as f:
        resp = requests.post(
            f"{WHISPER_API_URL}/transcribe",
            files={"audio": (os.path.basename(chunk_path), f, mime)},
            params={"translate": translate},
            timeout=300,
            headers={"ngrok-skip-browser-warning": "true"},
        )
    resp.raise_for_status()
    return resp.json()["transcript"]


def transcribe_all(chunks: list[str], translate: bool = True) -> str:
    total = len(chunks)
    print(f"Transcribing {total} chunk(s) with up to {MAX_WORKERS} in parallel...")
    results = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_index = {
            executor.submit(transcribe_chunk, chunk, translate): i
            for i, chunk in enumerate(chunks)
        }
        for future in as_completed(future_to_index):
            i = future_to_index[future]
            try:
                results[i] = future.result()
                print(f"  ✓ Chunk {i+1}/{total} done")
            except Exception as e:
                print(f"  ✗ Chunk {i+1}/{total} failed: {e}")
                results[i] = ""

    print("Transcription completed.")
    return "\n".join(results[i] for i in range(total))