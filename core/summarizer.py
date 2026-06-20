from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableLambda , RunnablePassthrough
import os


def load_llm():
    return ChatMistralAI(
        model = "mistral-small-2603",
        mistral_api_key = os.getenv("MISTRAL_API_KEY"),
        temperature = 0.3
    )

def transcript_splitter(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
    return splitter.split_text(transcript)

def summarize(transcript: str) -> str:
    llm = load_llm()

    summary_prompt = ChatPromptTemplate.from_messages(
        [
        ("system", "Summarize this portion of a meeting transcript concisely."),
        ("human", "{text}"),
    ]
    )

    map_chain = summary_prompt | llm | StrOutputParser()

    chunks = transcript_splitter(transcript)

    chunk_summaries = [ map_chain.invoke({"text": chunk}) for chunk in chunks]

    combined_summary = "\n\n".join(chunk_summaries)

    overall_summary_prompt = ChatPromptTemplate.from_messages([
        ("system", 
        """You are an expert meeting summarizer. Combine these partial summaries 
            into one final professional meeting summary in bullet points."""),

        ("human", "{text}"),
    ])

    overall_summary_chain = (
        overall_summary_prompt | llm | StrOutputParser()
    )

    return overall_summary_chain.stream({"text": combined_summary})


def generate_title(transcript:str ) -> str:
    llm = load_llm()

    title_prompt = ChatPromptTemplate.from_messages(
        [
        ("system", "Generate a concise, Professional and  descriptive title for this meeting transcript (max 8 words) , return only title nothing else ."),
        ("human", "{text}"),
    ]
    )

    title_chain = RunnableLambda(lambda x: {"text": x}) | title_prompt | llm | StrOutputParser()

    return title_chain.invoke(transcript[:2000])

