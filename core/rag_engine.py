import os
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda , RunnablePassthrough , RunnableLambda
from core.vector_store import load_vector_store , get_retriever , create_vector_store


def load_llm():
    return ChatMistralAI(
        model = "mistral-small-2603",
        mistral_api_key = os.getenv("MISTRAL_API_KEY"),
        temperature = 0.3
    )


def format_doc(docs):
    return "\n\n".join([doc.page_content for doc in docs])


def build_rag_chain(transcript: str):
    vector_store = create_vector_store(transcript)
    retriever = get_retriever(vector_store, k=4)
    llm = load_llm()

    rag_prompt = ChatPromptTemplate.from_messages(
         [(
            "system",
            """You are an expert meeting assistant. Answer the user's question 
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say: 
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}""",
        ),
        ("human", "{question}"),
    ]
    )


    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_doc),
            "question": RunnablePassthrough()
        }
        | rag_prompt | llm | StrOutputParser()
    )

    return rag_chain



def load_rag_chain():
    vector_store = load_vector_store()
    retriever = get_retriever()
    llm = load_llm()

    rag_prompt = ChatPromptTemplate.from_messages(
        [
        (
            "system",
            """You are an expert meeting assistant. Answer the user's question 
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say: 
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}""",
        ),
        ("human", "{question}"),
    ]
    )

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_doc),
            "question": RunnablePassthrough()
        }
        | rag_prompt | llm | StrOutputParser()
    )

    return rag_chain

def ask_question(rag_chain, question: str) -> str:
    return rag_chain.invoke(question)
    