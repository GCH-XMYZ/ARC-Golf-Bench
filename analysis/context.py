"""Offline context/compaction interpretation. No model calls or runtime imports."""
import json


def request_context(body, *, protocol):
    items = body.get("input" if protocol == "openai-responses" else "messages") or []
    latest_user = next((item for item in reversed(items)
                        if isinstance(item, dict) and item.get("role") == "user"), {}) \
        if isinstance(items, list) else items
    text = json.dumps(latest_user, ensure_ascii=False).lower()
    markers = ("context checkpoint compaction", "your task is to create a detailed summary")
    return {"summary_prompt_detected": any(marker in text for marker in markers),
            "classification_basis": "CLI prompt text; not a provider compaction event"}
