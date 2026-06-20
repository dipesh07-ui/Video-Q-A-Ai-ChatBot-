from dotenv import load_dotenv
from utils.audio_processor import process_input as process_audio , cleanup_chunks
from core.transcriber import transcribe_all
from core.rag_engine import build_rag_chain, ask_question
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_key_questions

load_dotenv()

def run_pipeline(source: str)->dict:
    audio_chunks = process_audio(source)
    full_transcript = transcribe_all(audio_chunks)
    cleanup_chunks(audio_chunks)
    summary_stream = summarize(full_transcript)
    title = generate_title(full_transcript)
    key_questions = extract_key_questions(full_transcript)
    decisions = extract_decisions(full_transcript)
    action_items = extract_action_items(full_transcript)
    rag_chain = build_rag_chain(full_transcript)
    

    return {
        "title": title,
        "summary_stream": summary_stream,
        "action_items": action_items,
        "decisions": decisions,
        "key_questions": key_questions,
        "rag_chain": rag_chain  
    }


if __name__ == "__main__":
    source = input("Enter the path to the meeting video or audio file: ")
    results = run_pipeline(source)
    summary = ""

    for chunk in results["summary_stream"]:
        summary += chunk

    print("\n" + "=" * 60)
    print(f"📌 Title: {results['title']}")
    print(f"\n📋 Summary:\n{summary}")
    print(f"\n✅ Action Items:\n{results['action_items']}")
    print(f"\n🔑 Key Decisions:\n{results['decisions']}")
    print(f"\n❓ Open Questions:\n{results['key_questions']}")
    print("=" * 60)

    print("\nYou can now ask questions about the meeting using the RAG engine.")
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(results["rag_chain"], question)
        print(f"\n🤖 Assistant: {answer}\n")

