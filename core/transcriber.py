from dotenv import load_dotenv
from groq import Groq
from faster_whisper import WhisperModel
import os
from pydub import AudioSegment
import requests
load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")  
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

_model = None

def load_model():
    global _model
    if _model is None:
      print(f"Loading Whisper model: {WHISPER_MODEL}...")
      _model = WhisperModel(
        WHISPER_MODEL,
        device="cpu",
        compute_type="int8"
      )
      print("Whisper Model loaded.")  
    
    return _model


# def transcribe_chunk(chunk_path: str, translate: bool = True):

#     with open(chunk_path, "rb") as audio_file:

#         if translate:
#             result = client.audio.translations.create(
#                 file=audio_file,
#                 model="whisper-large-v3"
#             )
#         else:
#             result = client.audio.transcriptions.create(
#                 file=audio_file,
#                 model="whisper-large-v3-turbo"
#             )

#     return result.text

def transcribe_chunk(chunk_path: str, translate: bool = True):
    model = load_model()
    task = "translate" if translate else "transcribe"
    segments, info = model.transcribe(chunk_path, task=task,beam_size=5)
    transcript = " ".join([segment.text for segment in segments])
    return transcript



def transcribe_all(chunks: list[str] ,translate: bool= True) -> str:
   full_transcription = []
   for i,chunk in enumerate(chunks):
         print(f"Transcribing chunk {i+1}/{len(chunks)}...")
         text = transcribe_chunk(chunk,translate=translate)
         full_transcription.append(text)
         
   print("Transcription completed.")
   return "\n".join(full_transcription)



