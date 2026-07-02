"""
Core agent logic. Handles the full conversation turn:
  1. Build a retrieval query from conversation history
  2. Fetch relevant catalog items via FAISS
  3. Call Gemini with system prompt + context + history
  4. Parse structured JSON response
"""

import json
import os
import re

import google.generativeai as genai

HEADER = "| # | Name | Test Type | Keys | Duration | Languages | URL |"
DIVIDER = "|---|------|-----------|------|----------|-----------|-----|"


def build_table(recs: list[dict]) -> str:
    """Build the markdown recommendations table from the structured list."""
    rows = [HEADER, DIVIDER]
    for i, r in enumerate(recs, 1):
        name = r.get("name", "")
        tt = r.get("test_type", "")
        keys = r.get("keys", "")
        dur = r.get("duration", "") or "-"
        lang = r.get("languages", "") or "-"
        url = r.get("url", "")
        rows.append(f"| {i} | {name} | {tt} | {keys} | {dur} | {lang} | <{url}> |")
    return "\n".join(rows)

from agent.prompts import (
    SYSTEM_PROMPT,
    build_context_block,
    build_user_message_with_context,
)
from agent.retriever import get_retriever

# Gemini setup
_GEMINI_CONFIGURED = False


def _configure_gemini():
    global _GEMINI_CONFIGURED
    if not _GEMINI_CONFIGURED:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable not set")
        genai.configure(api_key=api_key)
        _GEMINI_CONFIGURED = True


# Generation config — low temperature for grounded, factual responses
GENERATION_CONFIG = genai.GenerationConfig(
    temperature=0.2,
    max_output_tokens=8192,
)

GEMINI_MODEL = "gemini-2.5-flash"

EMPTY_RESPONSE = {
    "reply": "I'm sorry, I encountered an error. Could you rephrase your question?",
    "recommendations": None,
    "end_of_conversation": False,
}


def build_retrieval_query(messages: list[dict]) -> str:
    """
    Synthesize a retrieval query from the full conversation history.
    Focuses on the most recent user intent plus any accumulated constraints.
    """
    # Collect all user messages for context
    user_messages = [m["content"] for m in messages if m["role"] == "user"]
    if not user_messages:
        return ""

    # Combine all user messages to capture accumulated context
    combined = " ".join(user_messages)

    # Keep it under 512 chars for embedding efficiency
    return combined[:512]


def extract_json_from_response(text: str) -> dict:
    """
    Parse the JSON block from the LLM response.
    Handles ```json ... ``` fences and bare JSON.
    Uses outermost-brace extraction to handle nested objects/arrays.
    """
    # Find the outermost { ... } in the text
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    return {}


def validate_and_clean_response(raw: dict, catalog_urls: set[str]) -> dict:
    """
    Enforce schema correctness:
    - reply must be a non-empty string
    - recommendations must only contain catalog URLs
    - end_of_conversation must be bool
    """
    reply = str(raw.get("reply", "")).strip()
    if not reply:
        reply = "I'm here to help you find the right SHL assessment. Could you tell me more about the role?"

    recs_raw = raw.get("recommendations")
    # null / missing means no recommendations this turn
    if not isinstance(recs_raw, list) or len(recs_raw) == 0:
        recs_raw = None

    clean_recs = None
    if recs_raw:
        clean_recs = []
        for rec in recs_raw:
            if not isinstance(rec, dict):
                continue
            url = rec.get("url", "")
            name = rec.get("name", "")
            # Reject any URL not in the scraped catalog
            if url and url not in catalog_urls:
                retriever = get_retriever()
                found = retriever.get_by_name(name)
                if found:
                    url = found.get("url", "")
                else:
                    continue  # drop hallucinated item
            if name and url:
                def _clean_field(val) -> str:
                    s = str(val).strip() if val is not None else ""
                    # Normalize any placeholder for "empty" to a plain dash
                    if not s or s in ("—", "–", "�", "-", "not listed", "N/A", "n/a"):
                        return "-"
                    return s

                clean_recs.append({
                    "name": name,
                    "url": url,
                    "test_type": str(rec.get("test_type", "")).strip(),
                    "keys": str(rec.get("keys", "")).strip(),
                    "duration": _clean_field(rec.get("duration")),
                    "languages": _clean_field(rec.get("languages")),
                })
        # Cap at 10; treat empty list as null
        clean_recs = clean_recs[:10] or None

    end_of_conv = bool(raw.get("end_of_conversation", False))
    # Only allow end_of_conversation=True if there are recommendations
    if end_of_conv and not clean_recs:
        end_of_conv = False

    # Always strip any table the LLM added to reply — we generate the canonical one
    lines = reply.splitlines()
    reply = "\n".join(l for l in lines if not l.strip().startswith("|")).strip()

    # Append our canonical table when there are recommendations
    if clean_recs:
        reply = reply + "\n\n" + build_table(clean_recs)

    return {
        "reply": reply,
        "recommendations": clean_recs,
        "end_of_conversation": end_of_conv,
    }


def chat(messages: list[dict]) -> dict:
    """
    Main entry point. Takes a list of {"role": ..., "content": ...} messages
    and returns the next agent response dict.
    """
    _configure_gemini()
    retriever = get_retriever()
    catalog_urls = {item["url"] for item in retriever.get_all()}

    # Build retrieval query from full history
    query = build_retrieval_query(messages)
    catalog_items = retriever.search(query, top_k=15) if query else []
    context_block = build_context_block(catalog_items)

    # Build Gemini conversation: inject context into the last user message
    gemini_messages = []
    for i, msg in enumerate(messages):
        role = "user" if msg["role"] == "user" else "model"
        content = msg["content"]

        # Inject catalog context into the final user message only
        if i == len(messages) - 1 and role == "user":
            content = build_user_message_with_context(content, context_block)

        gemini_messages.append({"role": role, "parts": [content]})

    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=SYSTEM_PROMPT,
        generation_config=GENERATION_CONFIG,
    )

    try:
        response = model.generate_content(gemini_messages)
        raw_text = response.text
    except Exception as e:
        print(f"Gemini API error: {e}")
        return EMPTY_RESPONSE

    raw_json = extract_json_from_response(raw_text)
    if not raw_json:
        # Fallback: if LLM returned plain text instead of JSON
        return {
            "reply": raw_text.strip()[:1000] if raw_text else EMPTY_RESPONSE["reply"],
            "recommendations": None,
            "end_of_conversation": False,
        }

    return validate_and_clean_response(raw_json, catalog_urls)
