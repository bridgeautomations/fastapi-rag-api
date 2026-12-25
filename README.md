# Bridge Automations — FastAPI RAG API

A lightweight Retrieval-Augmented Generation (RAG) API built with **FastAPI**, **OpenAI embeddings (`text-embedding-3-small`)**, **cosine similarity search**, and **`gpt-4o-mini`**.

## What It Does
- **Grounded Q&A (`POST /chat`)**: Turns the user's question into an embedding, finds the top matching lines in `knowledge.txt`, and sends only those lines as context to `gpt-4o-mini`.
- **Anti-Hallucination Guardrail**: If the best match scores below `MIN_SCORE` (`0.30`), returns a safe fallback message without calling `gpt-4o-mini`.
- **Source Transparency**: Returns the matched text snippets and similarity scores alongside every answer.
- **Health Check (`GET /health`)**: Confirms the server is online and reports how many knowledge chunks loaded.
- **CORS Ready**: Includes `CORSMiddleware` so web frontends can call the API (swap `"*"` for the client's exact domain before going live).

## Project Files
- `main.py` — FastAPI server, CORS setup, `/health` and `/chat` endpoints
- `rag_engine.py` — Embedding creation, file loading, and cosine similarity search
- `knowledge.txt` — Plain-text knowledge base (one fact per line)
- `requirements.txt` — Python packages needed to run the project
- `.env.example` — Template showing the required `OPENAI_API_KEY` variable

## Sample Test Results
- **In-scope (typo-tolerant):** `"hwo much does starter ai chatbot costs? ?"` → matches pricing chunk (`0.6429`) → `"The Starter AI Chatbot costs $450 as a one-time fee."`
- **Off-topic guardrail:** `"who won 2011 cricket world cup ?"` → top score `0.0804` (below `0.30`) → returns fallback message without calling `gpt-4o-mini`.

## How to Run Locally (Python 3.10+ recommended)
1. Clone this repository and open the folder.
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```
3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and add your real OpenAI API key:
   ```bash
   cp .env.example .env
   ```
5. Start the server:
   ```bash
   fastapi dev main.py
   ```
6. Open `http://127.0.0.1:8000/docs` in your browser to test `/health` and `/chat`.