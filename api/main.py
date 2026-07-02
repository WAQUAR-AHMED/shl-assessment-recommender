"""
FastAPI service for the SHL Assessment Recommender.

Endpoints:
  GET  /health  — readiness check
  POST /chat    — stateless multi-turn conversation
"""

import os
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

# --- Pydantic models (schema is non-negotiable per assignment) ---

class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1)


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str
    keys: str = ""
    duration: str = ""
    languages: str = ""


class ChatResponse(BaseModel):
    reply: str
    recommendations: Optional[list[Recommendation]] = None
    end_of_conversation: bool


# --- Lifespan: warm up retriever on startup ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-load the FAISS index and embedding model so the first /chat
    # call doesn't pay the cold-start penalty inside the 30s timeout.
    try:
        from agent.retriever import get_retriever
        get_retriever()
        print("Retriever loaded successfully")
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
        print("Run python indexer/build_index.py to build the index before starting.")
    yield


app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent that recommends SHL Individual Test assessments.",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Endpoints ---

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages array cannot be empty")

    # Validate roles
    for msg in request.messages:
        if msg.role not in ("user", "assistant"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid role '{msg.role}'. Must be 'user' or 'assistant'."
            )

    # Last message must be from user
    if request.messages[-1].role != "user":
        raise HTTPException(
            status_code=400,
            detail="Last message must be from the user."
        )

    # Convert to plain dicts for agent
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    from agent.agent import chat
    result = chat(messages)

    recs = result.get("recommendations")
    return ChatResponse(
        reply=result["reply"],
        recommendations=[
            Recommendation(
                name=r["name"],
                url=r["url"],
                test_type=r.get("test_type", ""),
                keys=r.get("keys", ""),
                duration=r.get("duration", ""),
                languages=r.get("languages", ""),
            )
            for r in recs
        ] if recs else None,
        end_of_conversation=result.get("end_of_conversation", False),
    )
