"""
Fetches the SHL product catalog from the official JSON endpoint.
Outputs data/catalog.json with normalised field names used by the rest of the system.

Run: python scraper/scrape_catalog.py
"""

import json
import re
import time
from pathlib import Path

import httpx

CATALOG_JSON_URL = (
    "https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json"
)
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "catalog.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


def fetch_catalog() -> list[dict]:
    print(f"Fetching catalog from:\n  {CATALOG_JSON_URL}\n")
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        resp = client.get(CATALOG_JSON_URL, headers=HEADERS)
        resp.raise_for_status()

    # The source JSON contains embedded control characters in some description
    # fields; strict=False tells the parser to accept them rather than error.
    raw: list[dict] = json.loads(resp.content, strict=False)
    print(f"Received {len(raw)} items from source")
    return raw


def clean(value: str) -> str:
    """Strip control characters and Unicode replacement chars from a string."""
    return re.sub(r"[\x00-\x1f\x7f�]+", "", value).strip()


def normalise(item: dict) -> dict:
    """
    Map source field names to the schema used by the indexer and agent:

    Source field   → Catalog field
    ------------------------------------
    link           → url
    keys (list)    → test_type (comma-joined string)
    remote         → remote_testing
    adaptive       → adaptive_irt
    """
    keys_list: list[str] = item.get("keys") or []
    test_type = ", ".join(k for k in keys_list if k)

    return {
        "name": clean(item.get("name", "")),
        "url": clean(item.get("link", "")),
        "test_type": clean(test_type),
        "description": clean(item.get("description", "")),
        "remote_testing": clean(item.get("remote", "")).lower(),
        "adaptive_irt": clean(item.get("adaptive", "")).lower(),
        "job_levels": [clean(j) for j in (item.get("job_levels") or []) if j],
        "languages": [clean(l) for l in (item.get("languages") or []) if l],
        "duration": clean(item.get("duration", "")),
    }


def main():
    start = time.time()
    raw = fetch_catalog()

    catalog = []
    skipped = 0
    for item in raw:
        if item.get("status", "ok") != "ok":
            skipped += 1
            continue
        entry = normalise(item)
        if not entry["name"] or not entry["url"]:
            skipped += 1
            continue
        catalog.append(entry)

    elapsed = time.time() - start
    print(f"Normalised: {len(catalog)} items  |  skipped: {skipped}  |  {elapsed:.1f}s")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(catalog, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved to {OUTPUT_PATH}")

    # Quick sanity sample
    print("\nSample (first 3 items):")
    for entry in catalog[:3]:
        print(f"  {entry['name']}")
        print(f"    url:       {entry['url'][:70]}")
        print(f"    test_type: {entry['test_type'][:60]}")
        print(f"    duration:  {entry['duration'] or '—'}")
        print(f"    languages: {entry['languages'][:3]}")


if __name__ == "__main__":
    main()
