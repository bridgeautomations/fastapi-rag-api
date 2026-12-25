import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from rag_engine import load_knowledge, retrieve_top_chunks  # NEW

# Load variables from .env into the environment
load_dotenv()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Guest list: "*" allows any website while testing
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# NEW: Build the vector index once at startup (not on every chat message)
MIN_SCORE = 0.30
knowledge_index = load_knowledge(client, filepath="knowledge.txt")

class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"

@app.get("/health")
def health_check():
    return {"status": "online", "service": "Bridge Automations RAG API","chunks_loaded": len(knowledge_index)} # NEW: sanity check

@app.post("/chat")
def chat_endpoint(payload: ChatRequest):
    try:
        # NEW: Find the top 2 matching lines from knowledge.txt
        chunks = retrieve_top_chunks(client, payload.question, knowledge_index, top_k=2)

        # NEW: Guardrail — stop here if nothing matches closely enough
        if not chunks or chunks[0]["score"] < MIN_SCORE:
            return {
                "session_id": payload.session_id,
                "answer": "I don't have that information in my knowledge base. Please contact Bridge Automations directly.",
                "sources": chunks,
            }

        # NEW: Glue matching lines into a bulleted context block

        context = "\n".join(f"- {c['text']}" for c in chunks)

        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are the Bridge Automations assistant. "
                        "Answer strictly using the context below. "
                        "If the context does not answer the question, say you don't know.\n\n"
                        f"Context:\n{context}"},
                {"role": "user", "content": payload.question}
            ]
        )
        return {
            "session_id": payload.session_id,
            "answer": completion.choices[0].message.content,
            "sources": chunks,  # NEW: shows matched text + score
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))