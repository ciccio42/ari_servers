# Valutazione del router (llm.router_rag)

Misura la decisione del router del LLM server (RAG `high_level_unisa` o LLM) su domande etichettate, senza far girare
il RAG: la stessa chiamata del server (prompt di ARI + `llm/prompts/router_unisa.txt` + schema `ROUTER_SCHEMA`), RAG se
`intent` è `unisa` e `confidence` < `llm.router_threshold`. Circa 12 s per 93 domande.

| File | Contenuto |
|---|---|
| `questions.json` | 50 domande da mandare al RAG (anche senza nominare l'Università di Salerno) e 43 da lasciare all'LLM |
| `questions_names.json` | nomi di persone dell'Ateneo, anche storpiati dalla trascrizione, e personaggi famosi |
| `prompt_ari.txt` | il `Prompt` di ARI (`demo_utils/text_manager/phrases_rasa.yml`, `{max_char}` = 250) del 04/12/2026: copiarlo di nuovo se cambia |
| `eval_router.py` | la valutazione |

```bash
docker exec llm_server sh -c "cd /workspace && PYTHONPATH=common:llm python llm/router_eval/eval_router.py \
    llm/router_eval/prompt_ari.txt llm/prompts/router_unisa.txt llm/router_eval/questions.json"
```

Risultati del 04/12/2026 (due giri ciascuno): prompt precedente 40-42/50 instradate, 43/43 lasciate all'LLM; prompt
attuale (sezione con gli argomenti dei documenti, domande pratiche sull'università, confidence sui dati specifici)
48-49/50 e 43/43; `questions_names.json` 8/8 e 5/5. Le domande della valutazione non vanno negli esempi del prompt.
| `router_unisa.before_2026-12-04.txt` | il prompt del router prima della sezione sugli argomenti dei documenti (per tornare indietro) |
