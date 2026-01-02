import os
from langchain_google_genai import ChatGoogleGenerativeAI


def get_llm():
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    # langchain-google-genai GOOGLE_API_KEY'i env'den okur
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0.7,
        max_tokens=700,
    )
