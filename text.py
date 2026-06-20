from dotenv import load_dotenv
load_dotenv()
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_key_questions
from rich import print



source = "https://youtu.be/LmcKnx-xeRw?si=M8STFifB0jTkvIMo"
chunks = process_input(source)
transribe = transcribe_all(chunks,translate=False)

print("=====Transcribe Completed=====")
print(transribe[:1000] + "...\n")


title = generate_title(transribe)
summary = summarize(transribe)

print("\n=====Title=====")
print(title)
print("\n=====Summary=====")
for chunk in summary:
    print(chunk, end="", flush=True)

print("\n=====Extracting Action Items=====")
action_items = extract_action_items(transribe)
print(action_items)
print("\n=====Extracting Decisions=====")
decisions = extract_decisions(transribe)
print(decisions)
print("\n=====Extracting Key Questions=====")
key_questions = extract_key_questions(transribe)
print(key_questions)

print("\n=====All tasks completed=====")