#!/bin/bash
# Copies to the second Spark of the cluster (section cluster of config/servers.yaml) what its servers need, over the
# cable of the cluster: the code and the configuration, the knowledge bases of its RAGs, the Hugging Face caches
# (models/rag: embeddings and rerankers; models/vllm: the model of the vLLM engine), the models of Ollama of its RAGs,
# the Docker images (ari_rag_server, vLLM, Ollama) and the compile caches of vLLM (Docker volume). Only what is
# missing or changed is copied (rsync; the images when their ID differs): run it again after a change of the models.
#
# Usage, on the central Spark, from ari_servers: bash run_servers.bash sync   (or bash cluster/sync_second_spark.bash)
# The first time: about 100 GB, minutes on the cable of the cluster.

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)   # ari_servers
cd "$ROOT_DIR" || exit 1
export ARI_SERVERS_CONFIG=${ARI_SERVERS_CONFIG:-config/servers.yaml}

# the cluster and, for the RAGs of the second Spark: knowledge bases, models of Ollama; the images and the vLLM volume
eval "$(python3 - "$ARI_SERVERS_CONFIG" <<'PY'
import shlex, sys, yaml
c = yaml.safe_load(open(sys.argv[1])) or {}
cluster = c.get("cluster") or {}
remote = [str(s) for s in cluster.get("remote") or []]
kbs, ollama_models = [], []
for server in remote:
    if server.startswith("rag_"):
        section = c.get(server) or {}
        kbs.append(str(section.get("kb_dir", f"rag_knowledge_base/{server[4:]}")))
        if section.get("generator_backend") == "ollama":
            ollama_models.append(str(section.get("generator_model")))
images = ["ari_rag_server"] if any(s.startswith("rag_") for s in remote) else []
if "ollama" in remote:
    images.append("ollama/ollama:0.40.16")
if "vllm" in remote or "vllm_reranker" in remote:
    images.append(str((c.get("vllm") or {}).get("image", "vllm/vllm-openai:v0.31.0")))
print(f"HOST={shlex.quote(str(cluster.get('host') or ''))}")
print(f"DIR={shlex.quote(str(cluster.get('dir') or 'ARI-DEMO/ari_servers'))}")
print("KBS=" + shlex.quote(" ".join(kbs)))
print("OLLAMA_MODELS=" + shlex.quote(" ".join(ollama_models)))
print("IMAGES=" + shlex.quote(" ".join(dict.fromkeys(images))))
print("VLLM=" + ("1" if "vllm" in remote else ""))
print("VLLM_VOLUME=" + shlex.quote(str((c.get("vllm") or {}).get("cache_volume", "ari-vllm-cache-031"))))
print("VLLM_HF=" + shlex.quote(str((c.get("vllm") or {}).get("hf_home", "models/vllm"))))
PY
)" || exit 1
[ -n "$HOST" ] || { echo "no cluster.host in $ARI_SERVERS_CONFIG" >&2; exit 1; }
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST")
"${SSH[@]}" "mkdir -p $(printf %q "$DIR")/models/ollama/manifests $(printf %q "$DIR")/models/ollama/blobs" \
    || { echo "cannot reach $HOST over SSH" >&2; exit 1; }

echo "== code and configuration"
rsync -a --exclude=/models --exclude=/rag_knowledge_base --exclude=/latency_logs --exclude=/audio_files \
    --exclude=/run --exclude=.git --exclude=__pycache__ --exclude=/config/secrets.env \
    "$ROOT_DIR/" "$HOST:$DIR/" || exit 1

for kb in $KBS; do
    echo "== knowledge base $kb ($(du -sh "$kb" | cut -f1))"
    rsync -a --mkpath "$kb/" "$HOST:$DIR/$kb/" || exit 1
done

echo "== models/rag (embeddings and rerankers, $(du -sh models/rag | cut -f1))"
rsync -a --mkpath models/rag/ "$HOST:$DIR/models/rag/" || exit 1
if [ -n "$VLLM" ]; then
    echo "== $VLLM_HF (model of the vLLM engine, $(du -sh "$VLLM_HF" | cut -f1))"
    rsync -a --mkpath "$VLLM_HF/" "$HOST:$DIR/$VLLM_HF/" || exit 1
fi

# a model of Ollama: its manifest (manifests/<registry>/<namespace>/<name>/<tag>) and the blobs it lists
for model in $OLLAMA_MODELS; do
    name=${model%%:*}; tag=${model#*:}; [ "$tag" = "$model" ] && tag=latest
    [ "${name#*/}" = "$name" ] && name=library/$name
    manifest=manifests/registry.ollama.ai/$name/$tag
    [ -f "models/ollama/$manifest" ] || { echo "model $model not in models/ollama: bash ollama/docker/run.bash pull $model" >&2; exit 1; }
    files=$(python3 - "models/ollama/$manifest" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
for layer in [m["config"], *m["layers"]]:
    print("blobs/" + layer["digest"].replace(":", "-"))
PY
)
    echo "== Ollama model $model"
    printf '%s\n' "$manifest" $files | rsync -a --files-from=- models/ollama/ "$HOST:$DIR/models/ollama/" || exit 1
done

# Docker images: copied when the second Spark has not the same image ID
for image in $IMAGES; do
    here=$(docker image inspect -f '{{.Id}}' "$image" 2> /dev/null) || { echo "image $image not here" >&2; exit 1; }
    there=$("${SSH[@]}" docker image inspect -f '{{.Id}}' "$image" 2> /dev/null)
    if [ "$here" = "$there" ]; then
        echo "== image $image: already there"
        continue
    fi
    echo "== image $image ($(docker image inspect -f '{{.Size}}' "$image" | awk '{printf "%.0f GB", $1 / 1e9}'))"
    docker save "$image" | "${SSH[@]}" docker load || exit 1
done

# compile caches of vLLM (the first start of the engine takes about 7 minutes without them)
if [ -n "$VLLM" ] && docker volume inspect "$VLLM_VOLUME" > /dev/null 2>&1; then
    if "${SSH[@]}" docker volume inspect "$VLLM_VOLUME" > /dev/null 2>&1; then
        echo "== volume $VLLM_VOLUME: already there"
    else
        echo "== volume $VLLM_VOLUME (compile caches of vLLM)"
        helper=${IMAGES##* }   # an image both Sparks have, with tar
        "${SSH[@]}" docker volume create "$VLLM_VOLUME" > /dev/null || exit 1
        docker run --rm -v "$VLLM_VOLUME":/cache:ro --entrypoint tar "$helper" -C /cache -cf - . \
            | "${SSH[@]}" docker run --rm -i -v "$VLLM_VOLUME":/cache --entrypoint tar "$helper" -C /cache -xf - || exit 1
    fi
fi
echo "done: bash run_servers.bash start"
