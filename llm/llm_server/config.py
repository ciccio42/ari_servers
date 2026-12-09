"""Configuration of the LLM (+RAG) server: section `llm` of config/servers.yaml, LLM_<FIELD>, --<field>."""
from dataclasses import dataclass
from typing import Optional

from ari_servers import config


@dataclass
class LLMConfig:
    host: str = "0.0.0.0"
    port: int = 8010
    backend: str = "openai"  # see backends.BACKENDS: openai (ChatGPT), transformers (local, to port), echo (tests)
    model: str = "gpt-4o"  # OpenAI model, or Hugging Face id for the local backends
    model_dir: Optional[str] = None  # local backends: default models/llm/<model name>
    dtype: str = "bfloat16"
    max_new_tokens: int = 350  # local backends, as service.py of PepperDemo
    temperature: float = 0.3  # 0: greedy. ChatGPT: only the non-reasoning models (gpt-4o, gpt-4o-mini)
    timeout: float = 60.0  # seconds for one answer, the new attempts of the backend included
    # default system prompt, when the request gives none; {max_char} becomes max_char. None: no system prompt
    system_prompt_file: Optional[str] = "llm/prompts/ari_system.txt"
    max_char: int = 250  # length of the answers asked by the default system prompt
    history_length: int = 4  # messages kept per conversation, the request included (even: 4 = 2 requests + 2 answers)
    max_conversations: int = 200  # the oldest are dropped
    # default of the requests that do not say it. ChatGPT: file_search on the OpenAI vector store (section openai);
    # local backends: the retriever of rag.py (rag_index, embedding_model, reranker_model, top_k)
    rag: bool = False
    rag_index: str = "models/rag/index"
    embedding_model: str = "google/embeddinggemma-300m"  # defaults of rag.py of PepperDemo
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    top_k: int = 4
    # RAG servers (rag/<name>, see ari_servers/rag.py): "<name>=<url>, ...". A request with "rag": "<name>" asks
    # that server for the context and answers with its system prompt and its model (e.g. Ollama with qwen3.6)
    rag_servers: str = "department_office=http://localhost:8030"
    rag_timeout: float = 120.0  # seconds for the retrieval of a RAG server (its queue included)
    max_body_mb: int = 16  # the requests can carry an image (base64)
    # Router of the requests with "router": true and without "rag" and "llm" (the hybrid demo of ARI): the backend (ChatGPT) answers with
    # {"intent": "generale" | "unisa", "confidence": 0-1, "answer"}; an "unisa" request with confidence below
    # router_threshold is answered by the RAG server router_rag instead (if it fails: the answer of the backend).
    # Empty router_rag: no router. Only backends with generate_structured (openai)
    router_rag: str = ""
    router_threshold: float = 0.6
    router_prompt_file: Optional[str] = "llm/prompts/router_unisa.txt"  # appended to the system prompt
    # an answer of router_rag longer than router_summary_min_chars is rewritten by the backend with the system prompt
    # of the request and router_summary_prompt_file (only the facts of the RAG; contacts dropped unless asked, roles,
    # responsibilities and scientific information kept); a shorter one stays as it is. None: never rewritten
    router_summary_prompt_file: Optional[str] = "llm/prompts/router_summary.txt"
    router_summary_min_chars: int = 400


def load(argv=None) -> LLMConfig:
    return config.load(LLMConfig, "llm", "LLM", argv, description="LLM (+RAG) HTTP server")
