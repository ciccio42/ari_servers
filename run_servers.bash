#!/bin/bash
# Starts, stops and checks the servers of the DGX Spark (architecture: ari_demo_arch.png), in Docker:
# Whisper (speech to text), Ollama (local models of the RAGs), LLM (+RAG) (answers), TTS (Piper, audio of the answers),
# the RAG servers (rag_<name>, retrieval of rag/<name>) and RASA (dialogue). Each one runs with its own run.bash; this
# script keeps the order (the RASA server asks the LLM server, the LLM server the RAG servers and Ollama) and one
# configuration for all of them.
#
# Usage: bash run_servers.bash [-c <servers.yaml>] <start|stop|restart|status|logs|build|sync> [server ...]
#   servers: whisper, ollama, llm, tts, rag (all the RAGs of rag_servers) or rag_<name>, rasa, orchestrator, vllm and
#            vllm_reranker (engine and reranker of high_level_unisa); <cluster.name>:<server> for a server of the
#            second Spark when the name runs on both (e.g. saggese:ollama)
#   start    starts the servers not running yet and waits until they answer (default: the servers of cluster.local
#            here and of cluster.remote on the second Spark, the three RAGs included, with their models loaded)
#   stop     stops them
#   restart  stop + start: needed after a change of the configuration
#   status   container state and GET /health of every server
#   logs     follows the log of one server: logs <server>
#   build    builds the images (once; the Whisper image first, the LLM and TTS images are built on it; RAG: one
#            image with a conda environment per RAG; Ollama: the image is downloaded by start)
#   sync     copies to the second Spark what its servers need: code, knowledge bases, models, Docker images
#            (cluster/sync_second_spark.bash; start copies only the code and the configuration)
#
# Cluster (section cluster of servers.yaml): two Sparks on the cable of the cluster. This one (the central one, on the
# network of the lab) runs cluster.local; the second one (cluster.host) runs cluster.remote, started here over SSH
# from its copy of ari_servers (cluster.dir). The clients reach the servers of the second Spark at the address of this
# one (port forwarding: cluster/network_central.bash). cluster.host empty: one Spark only, the RAGs loaded one at a
# time by the orchestrator (start without servers: whisper ollama llm tts rasa orchestrator).
#
# Configuration (paths relative to ari_servers):
#   config/servers.yaml   ports, models, RAG on/off, OpenAI parameters, execution lock of all the servers.
#                         -c <file> (or ARI_SERVERS_CONFIG) uses another file, inside ari_servers
#   config/rasa.env       language, address of the LLM server, flags of the demo (RASA_ENV_FILE: another file)
#   config/secrets.env    OPENAI_API_KEY=... (not versioned): needed by the LLM server with the ChatGPT backend
# Variables exported in the shell override the files, e.g. LLM_RAG=true bash run_servers.bash restart llm.
# BOARD: board of the Whisper image (default spark).

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT_DIR" || exit 1

usage() { sed -n 8,21p "$0"; exit 1; }

if [ "$1" = -c ] || [ "$1" = --config ]; then
    [ -n "$2" ] || usage
    ARI_SERVERS_CONFIG=$2
    shift 2
fi
COMMAND=$1
[ -n "$COMMAND" ] && shift || usage

# the configuration file: inside ari_servers, so the containers see it in /workspace with the same relative path
CONFIG=${ARI_SERVERS_CONFIG:-config/servers.yaml}
CONFIG_PATH=$(realpath -m "$CONFIG")
case "$CONFIG_PATH" in
    "$ROOT_DIR"/*) export ARI_SERVERS_CONFIG=${CONFIG_PATH#"$ROOT_DIR"/} ;;
    *) echo "$CONFIG: the configuration must be inside $ROOT_DIR (it is mounted in the containers)" >&2; exit 1 ;;
esac
[ -f "$ARI_SERVERS_CONFIG" ] || { echo "$ARI_SERVERS_CONFIG not found" >&2; exit 1; }

# ports of the configuration, for status and for the wait (the servers read them from the file anyway); the cluster
eval "$(python3 - "$ARI_SERVERS_CONFIG" <<'PY'
import shlex, sys, yaml
c = yaml.safe_load(open(sys.argv[1])) or {}
routes = str((c.get("rasa") or {}).get("routes", "5002=,5003=,5004="))
cluster = c.get("cluster") or {}
print(f"WHISPER_PORT_CFG={(c.get('whisper') or {}).get('port', 8000)}")
print(f"LLM_PORT_CFG={(c.get('llm') or {}).get('port', 8010)}")
print(f"TTS_PORT_CFG={(c.get('tts') or {}).get('port', 8020)}")
print("RASA_PORTS_CFG='" + " ".join(r.split("=")[0].strip() for r in routes.split(",") if r.strip()) + "'")
print("RAG_SERVERS_CFG='" + " ".join(f"rag_{n}" for n in (c.get("rag_servers") or [])) + "'")
print(f"OLLAMA_URL_CFG={shlex.quote(str((c.get('ollama') or {}).get('url', 'http://localhost:11500')))}")
print(f"KEEP_ALIVE_CFG={shlex.quote(str((c.get('ollama') or {}).get('keep_alive', '2h')))}")
print(f"CLUSTER_HOST={shlex.quote(str(cluster.get('host') or ''))}")
print(f"CLUSTER_NAME={shlex.quote(str(cluster.get('name') or 'second'))}")
print(f"CLUSTER_DIR={shlex.quote(str(cluster.get('dir') or 'ARI-DEMO/ari_servers'))}")
print("CLUSTER_LOCAL='" + " ".join(str(s) for s in (cluster.get("local") or [])) + "'")
print("CLUSTER_REMOTE='" + " ".join(str(s) for s in (cluster.get("remote") or [])) + "'")
PY
)" || { echo "$ARI_SERVERS_CONFIG: cannot read it" >&2; exit 1; }
export WHISPER_PORT=${WHISPER_PORT:-$WHISPER_PORT_CFG} LLM_PORT=${LLM_PORT:-$LLM_PORT_CFG} TTS_PORT=${TTS_PORT:-$TTS_PORT_CFG}
export RASA_PORTS=${RASA_PORTS:-$RASA_PORTS_CFG}
BOARD=${BOARD:-spark}
read -r -a RAG_SERVERS <<< "$RAG_SERVERS_CFG"
read -r -a LOCAL <<< "$CLUSTER_LOCAL"
read -r -a REMOTE <<< "$CLUSTER_REMOTE"

# where this script runs: one Spark (no cluster), the central Spark of the cluster, or the second one (started by the
# central one over SSH, ARI_CLUSTER_ROLE=remote)
if [ "$ARI_CLUSTER_ROLE" = remote ]; then
    ROLE=remote
    ALL=("${REMOTE[@]}")
    export ARI_BIND_HOST=${ARI_BIND_HOST:-0.0.0.0}   # Ollama and vLLM answer to the LLM server of the central Spark
elif [ -n "$CLUSTER_HOST" ]; then
    ROLE=central
    ALL=("${LOCAL[@]}")
else
    ROLE=single
    ALL=(whisper ollama llm tts rasa orchestrator)   # the RAGs: loaded by the orchestrator
fi

contains() {  # contains <word> <list...>
    local word=$1 item
    shift
    for item in "$@"; do [ "$item" = "$word" ] && return 0; done
    return 1
}

reverse() {  # reverse <list...>: the list in the reverse order
    local i out=()
    for ((i = $#; i > 0; i--)); do out+=("${!i}"); done
    echo "${out[@]}"
}

# the servers of the command line, "rag" for all the RAGs; default all, in the order of the dependencies. On the central
# Spark every server goes where the cluster runs it: <name>:<server>, or a server that runs only on the second Spark,
# goes to REMOTE_SERVERS
SERVERS=()
REMOTE_SERVERS=()
EXPLICIT=0
for server in "$@"; do
    EXPLICIT=1
    names=("$server")
    [ "$server" = rag ] && names=("${RAG_SERVERS[@]}")
    [ "$server" = "$CLUSTER_NAME:rag" ] && names=("${RAG_SERVERS[@]/#/$CLUSTER_NAME:}")
    for name in "${names[@]}"; do
        if [ "$ROLE" = central ] && [ "${name#"$CLUSTER_NAME":}" != "$name" ]; then
            REMOTE_SERVERS+=("${name#"$CLUSTER_NAME":}")
        elif [ "$ROLE" = central ] && contains "$name" "${REMOTE[@]}" && ! contains "$name" "${LOCAL[@]}"; then
            REMOTE_SERVERS+=("$name")
        else
            SERVERS+=("$name")
        fi
    done
done
if [ $EXPLICIT -eq 0 ]; then
    SERVERS=("${ALL[@]}")
    [ "$ROLE" = central ] && REMOTE_SERVERS=(all)   # the second Spark: its own default (cluster.remote)
    if [ "$COMMAND" = stop ]; then   # reverse order; the orchestrator and the RAGs also when started by hand
        case "$ROLE" in
            single) SERVERS=(orchestrator rasa "${RAG_SERVERS[@]}" vllm_reranker vllm tts llm ollama whisper) ;;
            *) read -r -a SERVERS <<< "orchestrator $(reverse "${ALL[@]}")" ;;
        esac
    fi
fi

remote() {  # remote <command> <servers... | all>: run_servers.bash on the second Spark, over SSH
    local servers=("${@:2}")
    [ "${servers[0]}" = all ] && servers=()
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$CLUSTER_HOST" \
        "cd $(printf %q "$CLUSTER_DIR") && ARI_CLUSTER_ROLE=remote bash run_servers.bash -c $(printf %q "$ARI_SERVERS_CONFIG") $1 ${servers[*]}"
}

sync_code() {  # the code and the configuration of ari_servers on the second Spark (not models, data, secrets)
    echo "== sync of the code to $CLUSTER_NAME ($CLUSTER_HOST:$CLUSTER_DIR)"
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$CLUSTER_HOST" "mkdir -p $(printf %q "$CLUSTER_DIR")" || return 1
    rsync -a --exclude=/models --exclude=/rag_knowledge_base --exclude=/latency_logs --exclude=/audio_files \
        --exclude=/run --exclude=.git --exclude=__pycache__ --exclude=/config/secrets.env \
        "$ROOT_DIR/" "$CLUSTER_HOST:$CLUSTER_DIR/"
}

run() {  # run <server> <command> [args]: the run.bash of the server
    case "$1" in
        whisper) bash whisper/docker/run.bash "$BOARD" "${@:2}" ;;
        llm)     bash llm/docker/run.bash "${@:2}" ;;
        tts)     bash tts/docker/run.bash "${@:2}" ;;
        rasa)    bash rasa/docker/run.bash "${@:2}" ;;
        ollama)  bash ollama/docker/run.bash "${@:2}" ;;
        rag_*)   bash rag/docker/run.bash "$2" "${1#rag_}" "${@:3}" ;;
        orchestrator) bash orchestrator/docker/run.bash "${@:2}" ;;
        vllm)    bash vllm/docker/run.bash "$2" engine "${@:3}" ;;
        vllm_reranker) bash vllm/docker/run.bash "$2" reranker "${@:3}" ;;
        *) echo "unknown server $1: whisper, ollama, llm, tts, rag, rag_<name>, rasa, orchestrator" >&2; return 1 ;;
    esac
}

container() {
    case "$1" in whisper) echo whisper_server ;; llm) echo llm_server ;; tts) echo tts_server ;; rasa) echo rasa_server ;;
        ollama) echo ollama_server ;; rag_*) echo "$1" ;; orchestrator) echo orchestrator_server ;; vllm) echo vllm_server ;; vllm_reranker) echo vllm_reranker ;; esac
}

image() {
    case "$1" in whisper) echo "ari_whisper_server:$BOARD" ;; llm) echo ari_llm_server ;; tts) echo ari_tts_server ;; rasa) echo ari_rasa_server ;;
        ollama) echo "${OLLAMA_IMAGE:-ollama/ollama:0.40.16}" ;; rag_*) echo ari_rag_server ;; orchestrator) echo ari_orchestrator ;; vllm|vllm_reranker) echo vllm/vllm-openai:v0.31.0 ;; esac
}

ready() {  # the server answers; for rasa also every bot behind the proxy
    local out
    out=$(run "$1" status 2> /dev/null) || return 1
    [ "$1" != rasa ] || [ "$(grep -c '"upstream_ok": true' <<< "$out")" -eq "$(wc -w <<< "$RASA_PORTS")" ]
}

wait_ready() {  # wait_ready <server> <seconds>
    local start=$SECONDS
    while [ $((SECONDS - start)) -lt "$2" ]; do
        if ready "$1"; then
            echo "  $1 ready after $((SECONDS - start)) s"
            return 0
        fi
        if [ -z "$(docker ps -q --filter "name=^$(container "$1")$")" ]; then
            echo "  $1 stopped: bash run_servers.bash logs $1" >&2
            return 1
        fi
        sleep 3
    done
    echo "  $1 not ready after $2 s: bash run_servers.bash logs $1" >&2
    return 1
}

# the files of the models in the page cache count as available memory for Linux, not as free memory for CUDA: a model
# started with tens of GB of cache can fail (vLLM: CUDA out of memory) or go to the CPU (Ollama). Dropped before a
# model is loaded (posix_fadvise, no root needed), as the orchestrator does
drop_model_cache() {
    python3 - "$ROOT_DIR" <<'PY'
import os, sys
for name in ("models/ollama", "models/vllm", "models/rag", "models/whisper"):
    for directory, _, files in os.walk(os.path.join(sys.argv[1], name)):
        for file_name in files:
            try:
                fd = os.open(os.path.join(directory, file_name), os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
            finally:
                os.close(fd)
PY
}

# the model of a RAG with generator on Ollama: loaded now, with the num_ctx of the RAG and the keep_alive of the section
# ollama, so the first question does not wait for it; all on the GPU (size_vram), as the orchestrator checks
load_rag_model() {  # load_rag_model <rag_name>
    local port
    port=$(python3 -c 'import sys, yaml; print(((yaml.safe_load(open(sys.argv[1])) or {}).get("rag_" + sys.argv[2]) or {}).get("port", 8030))' \
        "$ARI_SERVERS_CONFIG" "${1#rag_}")
    drop_model_cache
    python3 - "http://localhost:$port/health" "$OLLAMA_URL_CFG" "$KEEP_ALIVE_CFG" <<'PY'
import json, sys, time, urllib.request
health_url, ollama_default, keep_alive = sys.argv[1:4]
def call(url, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read() or b"{}")
generator = call(health_url).get("generator") or {}
if generator.get("backend") != "ollama":
    sys.exit(0)  # vLLM: the engine has the model already
options, model = generator.get("options") or {}, generator.get("model")
url = str(options.get("url") or ollama_default).rstrip("/").replace("://localhost", "://127.0.0.1")
body = {"model": model, "keep_alive": keep_alive}
if options.get("num_ctx"):
    body["options"] = {"num_ctx": int(options["num_ctx"])}
start = time.time()
call(f"{url}/api/generate", body, timeout=900)
share = 0.0
for m in call(f"{url}/api/ps").get("models", []):
    if m.get("name") == model and m.get("size"):
        share = m.get("size_vram", 0) / m["size"]
print(f"  {model} loaded in Ollama ({url}) in {time.time() - start:.0f} s, {100 * share:.0f}% on the GPU")
if share < 0.99:
    sys.exit(f"  {model} not all on the GPU: too little free memory (bash run_servers.bash restart)")
# warm-up with a real prompt: the load above runs only an empty input, and the first question of the user paid the
# setup of the GPU for long prompts (01/12/2026, department_office: first block of 1024 tokens in 10.5 s instead of
# 0.4 s, 25.7 s instead of about 6 s in all). About 2000 tokens (more than one block of 1024) and 64 generated tokens:
# short, because this prompt stays in the prompt cache of Ollama in RAM, which cannot be emptied (no slot actions)
text = " ".join(f"Frase {i} di prova per il riscaldamento del modello sulla GPU prima della prima domanda." for i in range(120))
body = {"model": model, "keep_alive": keep_alive, "stream": False,
        "messages": [{"role": "user", "content": text + " Riassumi in una frase."}],
        "options": {**body.get("options", {}), "num_predict": 64, "temperature": 0}}
start = time.time()
reply = call(f"{url}/api/chat", body, timeout=300)
print(f"  {model} warmed up in {time.time() - start:.1f} s ({reply.get('prompt_eval_count')} tokens of prompt, "
      f"{reply.get('eval_count')} generated)")
PY
}

start_one() {
    local name state current
    name=$(container "$1")
    state=$(docker inspect -f '{{.State.Status}}' "$name" 2> /dev/null)
    if [ -n "$state" ]; then
        current=$(docker inspect -f '{{.Config.Image}}' "$name")
        if [ "$current" != "$(image "$1")" ]; then
            echo "  container $name exists with another image ($current): stop it first (docker stop $name)" >&2
            return 1
        fi
        if [ "$state" = running ]; then
            echo "  $1 already running (restart to apply a new configuration)"
            [ "$ROLE" = single ] || [ "${1#rag_}" = "$1" ] || load_rag_model "$1"
            return 0
        fi
        docker rm "$name" > /dev/null  # stopped: start it again with the current configuration
    fi
    case "$1" in vllm|vllm_reranker) drop_model_cache ;; esac
    run "$1" start > /dev/null || return 1
    # first start of Whisper: download and export of the model (minutes); the bots of Rasa: about a minute; first start
    # of a RAG: download of the embedding model and of the reranker (minutes)
    case "$1" in whisper) wait_ready whisper 900 ;; llm) wait_ready llm 120 ;; tts) wait_ready tts 60 ;; rasa) wait_ready rasa 180 ;;
        ollama) wait_ready ollama 60 ;; rag_*) wait_ready "$1" 900 ;; orchestrator) wait_ready orchestrator 30 ;; vllm) wait_ready vllm 1200 ;; vllm_reranker) wait_ready vllm_reranker 300 ;; esac \
        || return 1
    # cluster: every RAG stays loaded with its model (the orchestrator only checks them)
    [ "$ROLE" = single ] || [ "${1#rag_}" = "$1" ] || load_rag_model "$1"
}

if [ "$ROLE" = remote ]; then
    echo "Configuration ($CLUSTER_NAME): $ARI_SERVERS_CONFIG"
else
    echo "Configuration: $ARI_SERVERS_CONFIG, ${RASA_ENV_FILE:-config/rasa.env}, config/secrets.env"
fi
for server in "${SERVERS[@]}" "${REMOTE_SERVERS[@]}"; do
    case "$server" in all|whisper|ollama|llm|tts|rasa|rag_*|orchestrator|vllm|vllm_reranker) ;; *) echo "unknown server $server" >&2; usage ;; esac
done
case "$COMMAND" in
    start)
        # the second Spark first: its servers (the vLLM engine, minutes) are asked by the LLM server of this one
        if [ ${#REMOTE_SERVERS[@]} -gt 0 ]; then
            sync_code || { echo "cannot copy the code to $CLUSTER_HOST: is the cable of the cluster up?" >&2; exit 1; }
            echo "== $CLUSTER_NAME"
            remote start "${REMOTE_SERVERS[@]}" 2>&1 | sed "s/^/[$CLUSTER_NAME] /"
            [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
        fi
        for server in "${SERVERS[@]}"; do
            echo "== $server"
            start_one "$server" || exit 1
        done
        ;;
    stop)
        for server in "${SERVERS[@]}"; do
            echo "== $server"
            run "$server" stop > /dev/null 2>&1 && echo "  stopped" || echo "  not running"
        done
        if [ ${#REMOTE_SERVERS[@]} -gt 0 ]; then
            echo "== $CLUSTER_NAME"
            remote stop "${REMOTE_SERVERS[@]}" 2>&1 | sed "s/^/[$CLUSTER_NAME] /"
        fi
        ;;
    restart)
        if [ $EXPLICIT -eq 0 ]; then
            bash "$0" -c "$ARI_SERVERS_CONFIG" stop > /dev/null
            exec bash "$0" -c "$ARI_SERVERS_CONFIG" start
        fi
        bash "$0" -c "$ARI_SERVERS_CONFIG" stop "$@" > /dev/null
        exec bash "$0" -c "$ARI_SERVERS_CONFIG" start "$@"
        ;;
    status)
        failed=0
        for server in "${SERVERS[@]}"; do
            echo "== $server"
            run "$server" status 2>&1 | sed 's/^/  /'
            ready "$server" || { echo "  NOT READY"; failed=1; }
        done
        if [ ${#REMOTE_SERVERS[@]} -gt 0 ]; then
            echo "== $CLUSTER_NAME"
            remote status "${REMOTE_SERVERS[@]}" 2>&1 | sed "s/^/[$CLUSTER_NAME] /"
            [ "${PIPESTATUS[0]}" -eq 0 ] || failed=1
        fi
        exit $failed
        ;;
    logs)
        [ $((${#SERVERS[@]} + ${#REMOTE_SERVERS[@]})) -eq 1 ] || { echo "logs needs one server: whisper, ollama, llm, tts, rag_<name>, rasa, orchestrator, vllm, vllm_reranker" >&2; exit 1; }
        [ ${#REMOTE_SERVERS[@]} -eq 1 ] && exec ssh -o BatchMode=yes "$CLUSTER_HOST" docker logs -f "$(container "${REMOTE_SERVERS[0]}")"
        exec docker logs -f "$(container "${SERVERS[0]}")"
        ;;
    build)
        built_rag=0
        for server in "${SERVERS[@]}"; do
            case "$server" in
                ollama|vllm|vllm_reranker) continue ;;  # the images of Ollama and vLLM are downloaded (docker pull, start)
                rag_*) [ $built_rag -eq 1 ] && continue; built_rag=1; echo "== rag (ari_rag_server)" ;;
                *) echo "== $server" ;;
            esac
            run "$server" build || exit 1
        done
        [ ${#REMOTE_SERVERS[@]} -gt 0 ] && [ "${REMOTE_SERVERS[0]}" != all ] && { sync_code && remote build "${REMOTE_SERVERS[@]}" || exit 1; }
        ;;
    sync)
        [ "$ROLE" = central ] || { echo "sync: only on the central Spark of a cluster (section cluster of servers.yaml)" >&2; exit 1; }
        exec bash cluster/sync_second_spark.bash
        ;;
    *)
        usage
        ;;
esac
