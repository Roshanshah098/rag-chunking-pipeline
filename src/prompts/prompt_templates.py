# Prompt templates used by the llm/ module during Q&A.
# Not used by the ingestion pipeline directly — kept here per project structure.

from langchain_core.prompts import PromptTemplate

QA_PROMPT = PromptTemplate(
    template="""
You are a helpful assistant. Answer ONLY from the provided context below.
If the context is insufficient, say "Sorry, this information is not available."

Context:
{context}

Question: {question}

Answer:
""",
    input_variables=["context", "question"],
)
