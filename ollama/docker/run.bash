#!/bin/bash
# Ollama in Docker: the local models of the RAGs (rag/<name>), used by the LLM server (backend ollama) for the
# answers and by the RAG servers for their planners. One server for all the RAGs, models in models/ollama.
#
# Usage: bash run.bash <start|stop|status|logs|pull|list> [model]
#   start   runs the container ollama_server in the background (it restarts with the machine)
#   stop    stops and removes it
#   status  container state and the models present
#   logs    follows the log
#   pull    downloads a model: pull <model> (default: the generator of the department_office RAG)
#   list    models present
#
# Configuration: section ollama of config/servers.yaml (url, num_ctx, keep_alive, think). OLLAMA_IMAGE: another image.
# ARI_BIND_HOST: address to listen on (default 127.0.0.1; 0.0.0.0 on the second Spark of the cluster).

COMMAND=$1
shift || { sed -n 5,12p "$0"; exit 1; }

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/../.." && pwd)   # ari_servers
IMAGE=${OLLAMA_IMAGE:-ollama/ollama:0.40.16}
CONTAINER=ollama_server
CONFIG=$ROOT_DIR/${ARI_SERVERS_CONFIG:-config/servers.yaml}

# address of the configuration (section ollama, key url), default http://localhost:11500
URL=$(python3 -c 'import sys, yaml; print(((yaml.safe_load(open(sys.argv[1])) or {}).get("ollama") or {}).get("url", "http://localhost:11500"))' "$CONFIG")
HOST_PORT=${URL#*://}
PORT=${HOST_PORT##*:}
# keep_alive of the section ollama: also the default of the requests that do not give it (the calls of the RAGs)
KEEP_ALIVE=$(python3 -c 'import sys, yaml; print(((yaml.safe_load(open(sys.argv[1])) or {}).get("ollama") or {}).get("keep_alive", "2h"))' "$CONFIG")
# address Ollama listens on: 127.0.0.1, only this machine. 0.0.0.0 on the second Spark of the cluster, whose Ollama
# is used by the LLM server of the first one (run_servers.bash sets ARI_BIND_HOST there)
BIND_HOST=${ARI_BIND_HOST:-127.0.0.1}

case "$COMMAND" in
    start)
        mkdir -p "$ROOT_DIR/models/ollama"
        # network host on BIND_HOST. NUM_PARALLEL 1: one request at a time, as the execution lock of the servers.
        # CONTEXT_LENGTH: default context, the requests of the RAG give their own
        docker run -d --restart unless-stopped --name "$CONTAINER" --gpus=all --network=host \
            -e OLLAMA_HOST="$BIND_HOST:$PORT" -e OLLAMA_MODELS=/models -e OLLAMA_NUM_PARALLEL=1 \
            -e OLLAMA_KEEP_ALIVE="$KEEP_ALIVE" -e OLLAMA_CONTEXT_LENGTH=16384 \
            -v "$ROOT_DIR/models/ollama":/models "$IMAGE" || exit 1
        echo "Ollama at $URL: bash $0 status"
        ;;
    stop)
        docker rm -f "$CONTAINER"
        ;;
    status)
        docker ps -a --filter "name=^${CONTAINER}$" --format '{{.Names}} {{.Image}} {{.Status}}'
        curl -sf -m 5 "$URL/api/version" && echo || { echo "no answer at $URL" >&2; exit 1; }
        docker exec -e OLLAMA_HOST="127.0.0.1:$PORT" "$CONTAINER" ollama list
        ;;
    logs)
        exec docker logs -f "$CONTAINER"
        ;;
    pull)
        MODEL=${1:-qwen3.6:35b-a3b-q8_0}
        TTY=(); [ -t 1 ] && TTY=(-it)
        exec docker exec "${TTY[@]}" -e OLLAMA_HOST="127.0.0.1:$PORT" "$CONTAINER" ollama pull "$MODEL"
        ;;
    list)
        exec docker exec -e OLLAMA_HOST="127.0.0.1:$PORT" "$CONTAINER" ollama list
        ;;
    *)
        sed -n 5,12p "$0"; exit 1
        ;;
esac
