"""Client of the answers (llm/ of ari_servers): the custom actions ask them here, instead of calling ChatGPT
themselves. Standard library only.

LLM_URL: address of the orchestrator (config/rasa.env: http://localhost:8040), which forwards the request to the LLM
server with the pair active in that moment (ChatGPT, or the RAG chosen with POST /load): the actions do not know which
RAG or model answers. Same API as the LLM server (POST /chat, POST /reset): http://localhost:8010 asks it directly.
LLM_TIMEOUT: seconds to wait for one answer; a little more than the timeout of the server, so its error arrives first.
Every failure (server unreachable, backend error, timeout) gives "": the actions then answer with their courtesy
phrase, as they did with ChatGPT.
"""
import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Optional

LLM_URL = os.environ.get("LLM_URL", "http://localhost:8010").rstrip("/")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "70"))

log = logging.getLogger(__name__)


def _post(path: str, payload: dict) -> dict:
    request = urllib.request.Request(f"{LLM_URL}{path}", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=LLM_TIMEOUT) as response:
        return json.load(response)


def chat(conversation_id: str, message: str, system: Optional[str] = None, rag: Optional[bool] = None,
         image_base64: Optional[str] = None, image_id: Optional[str] = None) -> str:
    """Answer of the LLM server to `message`, in the conversation `conversation_id` (it keeps the history).
    system: system prompt of this request (default: the one of the server; a RAG uses its own). rag: False for no
    documents (the questions about the scene), None: the active pair of the orchestrator decides. image_base64: a
    JPEG or WebP, for the questions about the scene; image_id: the same image uploaded by ARI to POST /image of the LLM
    server (binary, smaller)."""
    return chat_reply(conversation_id, message, system, rag, image_base64, image_id).get("text", "")


def chat_reply(conversation_id: str, message: str, system: Optional[str] = None, rag: Optional[bool] = None,
               image_base64: Optional[str] = None, image_id: Optional[str] = None) -> dict:
    """As chat(), the whole reply of the LLM server ("text", "model", "rag", "chunks", "rag_info", "total_s", ...);
    {} on failure."""
    payload = {"conversation_id": conversation_id, "message": message}
    for key, value in (("system", system), ("rag", rag), ("image_base64", image_base64), ("image_id", image_id)):
        if value is not None:
            payload[key] = value
    start = time.perf_counter()
    try:
        reply = _post("/chat", payload)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        log.error("LLM server %s: %s %s", LLM_URL, e.code, detail)
        return {}
    except (OSError, ValueError) as e:  # unreachable, timeout, bad JSON
        log.error("LLM server %s not reachable: %s", LLM_URL, e)
        return {}
    log.info("LLM server: %s, rag %s, history %s, %.2f s (queue %.2f s)", reply.get("served_model") or reply.get("model"),
             reply.get("rag"), reply.get("history"), time.perf_counter() - start, reply.get("queue_s", 0))
    return reply


def reset(conversation_id: str) -> None:
    try:
        _post("/reset", {"conversation_id": conversation_id})
    except (OSError, ValueError) as e:
        log.error("LLM server %s: reset failed: %s", LLM_URL, e)
