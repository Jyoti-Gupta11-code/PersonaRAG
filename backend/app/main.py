from fastapi import FastAPI

app = FastAPI(title="Personal RAG Chatbot")


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Personal RAG Chatbot API"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
