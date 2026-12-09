"""Valuta il router: stessa chiamata del LLM server (prompt di ARI + prompt del router [+ indizi]), decisione RAG se
intent unisa e confidence < soglia. Uso: eval_router.py <prompt_ari.txt> <router_prompt.txt> <questions.json> [hints]"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from llm_server import config
from llm_server.server import ROUTER_SCHEMA
from llm_server.backends.openai_chat import ChatGPTBackend

ari_prompt, router_prompt = open(sys.argv[1]).read(), open(sys.argv[2]).read().strip()
questions = json.load(open(sys.argv[3]))
use_hints = len(sys.argv) > 4 and sys.argv[4] == "hints"
hints = None
if use_hints:
    from llm_server.router_hints import RouterHints
    hints = RouterHints.from_config(config.load([]))
cfg = config.load([])
backend = ChatGPTBackend(cfg); backend.load()
THRESHOLD = cfg.router_threshold

def ask(q):
    system = ari_prompt + "\n\n" + router_prompt
    if hints:
        h = hints.hint(q)
        if h:
            system += "\n\n" + h
    data, _ = backend.generate_structured([{"role": "system", "content": system}, {"role": "user", "content": q}],
                                          ROUTER_SCHEMA, temperature=cfg.temperature, timeout=60, name="routed_answer")
    conf = float(data.get("confidence") or 0)
    return data.get("intent"), conf, data.get("intent") == "unisa" and conf < THRESHOLD

t = time.time()
items = [(label, q) for label in ("rag", "llm") for q in questions[label]]
with ThreadPoolExecutor(8) as pool:
    results = list(pool.map(lambda it: ask(it[1]), items))
wrong = {"rag": [], "llm": []}
for (label, q), (intent, conf, routed) in zip(items, results):
    ok = routed == (label == "rag")
    if not ok:
        wrong[label].append(f"{q}  [{intent} {conf:.2f}]")
n_rag, n_llm = len(questions["rag"]), len(questions["llm"])
for th in (0.6, 0.7, 0.85):
    rag_ok = sum(1 for (l, q), (i, c, _) in zip(items, results) if l == "rag" and i == "unisa" and c < th)
    llm_bad = sum(1 for (l, q), (i, c, _) in zip(items, results) if l == "llm" and i == "unisa" and c < th)
    print(f"  soglia {th}: RAG {rag_ok}/{n_rag}, LLM dirottate {llm_bad}/{n_llm}")
neg_unisa = [f"{q} [{c:.2f}]" for (l, q), (i, c, _) in zip(items, results) if l == "llm" and i == "unisa"]
print(f"  domande LLM con intento unisa: {len(neg_unisa)} {neg_unisa}")
print(f"domande da mandare al RAG instradate: {n_rag - len(wrong['rag'])}/{n_rag}")
print(f"domande da lasciare all'LLM rimaste:  {n_llm - len(wrong['llm'])}/{n_llm}")
for q in wrong["rag"]: print("  NON instradata:", q)
for q in wrong["llm"]: print("  instradata per errore:", q)
print(f"({time.time() - t:.0f} s)")
