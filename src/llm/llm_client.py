# Handles LLM calls (Groq / OpenAI / Gemini etc.)
# Not used by the ingestion pipeline directly — kept here per project structure.

import os
from langchain_groq import ChatGroq


def get_llm(model: str = "llama-3.1-8b-instant", temperature: float = 0.3):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to your .env file "
            "(and make sure main.py has called load_dotenv())."
        )
    return ChatGroq(
        model=model,
        temperature=temperature,
        api_key=api_key,
    )
