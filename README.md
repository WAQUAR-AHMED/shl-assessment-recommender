# SHL Assessment Recommender

A conversational AI agent that recommends SHL assessments based on job role requirements. Built for the SHL AI Intern Assignment.

## What it does

Send a conversation history to the `/chat` endpoint and receive:
- A natural-language reply (clarifying questions, recommendations, comparisons, or refusals)
- A list of relevant SHL assessments with names, URLs, and test types
- A flag indicating whether the conversation is complete

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/chat` | Conversational assessment recommender |

### POST /chat

**Request**
```json
{
  "messages": [
    {"role": "user", "content": "I need an assessment for a software engineer role"}
  ]
}
```

**Response**
```json
{
  "reply": "I can help with that. Are you looking for technical skills tests, cognitive ability tests, or personality assessments?",
  "recommendations": [
    {
      "name": "Verify - Numerical Reasoning",
      "url": "https://www.shl.com/products/product-catalog/view/verify-numerical-reasoning/",
      "test_type": "Ability & Aptitude"
    }
  ],
  "end_of_conversation": false
}
```

The API is **stateless** — send the full conversation history every call. Max 8 turns per conversation.

## Tech Stack

| Layer | Choice | Why |
|-------|--------|-----|
| API | FastAPI + Pydantic v2 | Strict schema enforcement, fast, async-ready |
| LLM | Google Gemini 1.5 Flash | Free tier, 1M token context, fast |
| Embeddings | `all-MiniLM-L6-v2` | Local, no API cost, 384-dim cosine search |
| Vector DB | FAISS IndexFlatIP | Zero infra, sub-ms search, runs in-process |
| Catalog | 377 SHL assessments | Covers Individual Test Solutions catalog |

## Project Structure

```
SHL/
├── api/
│   └── main.py              # FastAPI app, Pydantic models, endpoints
├── agent/
│   ├── agent.py             # Core chat logic, Gemini calls, JSON parsing
│   ├── prompts.py           # System prompt, context block builder
│   └── retriever.py         # FAISS semantic search, singleton loader
├── indexer/
│   └── build_index.py       # Builds data/faiss_index.pkl from catalog
├── scraper/
│   └── scrape_catalog.py    # SHL catalog scraper (reference)
├── tests/
│   └── test_conversations.py
├── data/
│   ├── catalog.json         # 377 SHL assessments (name, url, type, description)
│   └── faiss_index.pkl      # Pre-built FAISS index (~987 KB)
├── .env.example
├── render.yaml              # Render deployment config
└── Procfile
```

## Local Setup

**1. Clone and install dependencies**
```bash
pip install -r requirements.txt
```

**2. Set your Gemini API key**
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here
```
Get a free key at https://aistudio.google.com

**3. Build the vector index** (already included in `data/`, skip if present)
```bash
python indexer/build_index.py
```

**4. Start the server**
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**5. Test**
```bash
python tests/test_conversations.py
```

Or test manually:
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "I need a cognitive test for entry level analysts"}]}'
```

## Deployment (Render)

1. Push to GitHub
2. Create a new **Web Service** on [render.com](https://render.com)
3. Set environment variable: `GEMINI_API_KEY=your_key`
4. Render will auto-detect `render.yaml` and use:
   - **Build:** `pip install -r requirements.txt && python indexer/build_index.py`
   - **Start:** `uvicorn api.main:app --host 0.0.0.0 --port $PORT`

## Agent Behavior

| Situation | Behavior |
|-----------|----------|
| Vague query | Asks 1–2 clarifying questions before recommending |
| Clear query | Returns 1–10 ranked assessments |
| Follow-up constraint | Refines the recommendation list |
| Compare request | Side-by-side comparison of named assessments |
| Off-topic query | Politely refuses and redirects |
| Turn 8 reached | Returns `end_of_conversation: true` |

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GEMINI_API_KEY` | Yes | Google AI Studio API key |
