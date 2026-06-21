from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

def load_llm():
    return ChatMistralAI(
        model = "mistral-small-2603",
        mistral_api_key = os.getenv("MISTRAL_API_KEY"),
        temperature = 0.3
    )

def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
    return splitter.split_text(transcript)



def prompt_for_extraction(system_prompt: str, transcript: str) -> str:
    llm = load_llm()

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{transcript}")
    ])

    map_chain = prompt_template | llm | StrOutputParser()

    chunks = split_transcript(transcript)

    combined_results = [map_chain.invoke({"transcript": chunk}) for chunk in chunks]
    overall_result = "\n".join(combined_results)

    if len(chunks) == 1:
        return combined_results[0]

    overall_summary_prompt = ChatPromptTemplate.from_messages([
        ("system",
        f"""{system_prompt}

        You are now merging several partial extractions from different segments of the
        SAME transcript into one final result. Follow the exact same output format and
        rules described above. Do NOT write a generic summary — only merge, deduplicate,
        and renumber the items, keeping the original instructions' format."""),

        ("human", "{transcript}"),
    ])

    overall_summary_chain = (
        overall_summary_prompt | llm | StrOutputParser()
    )

    return overall_summary_chain.invoke({"transcript": overall_result})



def extract_action_items(transcript: str) -> str:
    return prompt_for_extraction(
       """You are an expert meeting analyst. From the meeting transcript, 
        extract all action items. For each provide:\n
        - Task description\n
        - Owner (who is responsible)\n
        - Deadline (if mentioned, else write 'Not specified')\n\n
        Format as a numbered list. If none found say 'No action items found.""" , transcript
    )

    


def extract_decisions(transcript: str) -> str:
    return prompt_for_extraction(
       """You are an expert meeting analyst. From the meeting transcript, 
        extract all decisions made. For each provide:\n
        - Decision description\n
        - Owner (who made the decision)\n
        - Context (if mentioned, else write 'Not specified')\n\n
        Format as a numbered list. If none found say 'No decisions found.""" , transcript
    )


def extract_key_questions(transcript: str) -> str:
    return prompt_for_extraction(
       """You are an expert meeting analyst. From the meeting transcript, 
        extract all key questions raised. For each provide:\n
        - Question description\n
        - Owner (who asked the question)\n
        - Context (if mentioned, else write 'Not specified')\n\n
        Format as a numbered list. If none found say 'No key questions found.""" , transcript
    )