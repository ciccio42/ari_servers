"""Orchestrator of the models of the DGX Spark (no ROS): the clients ask it for a pair LLM + RAG, it loads that pair
and unloads the previous one, so only one pair at a time takes the memory of the GPU.

A pair is an LLM, a RAG or both:
  llm  "<backend>:<model>" of the LLM server: "ollama:qwen3.6:35b-a3b" (loaded in Ollama), "vllm:qwen3.6-nvfp4" (the
       container of vLLM, vllm/docker/run.bash), "openai:gpt-4o" (nothing to load: the model runs at OpenAI)
  rag  the name of a RAG server (rag/<name>): its container is started; without "llm" the pair uses the generator of
       the RAG (its /health), which is loaded in Ollama with the options of the RAG (num_ctx) or started on vLLM; the
       other servers the RAG declares in "services" of its /health (e.g. vllm_reranker) are started too
Loading a pair: stop the RAG containers of the other RAGs, unload the other models of Ollama, start the RAG container
and wait for its /health, load the model in Ollama (keep_alive) or start vLLM and wait until it serves the model; vLLM
is stopped for every pair that does not use it. A RAG with generator_backend vllm starts vLLM together with its
container (both take minutes). Before a model is loaded the page cache of the model files is dropped: on the Spark
CUDA does not count it as free memory (vLLM: out of memory; Ollama: the model on the CPU, checked with size_vram).
Whisper, TTS, RASA and the LLM server are not
touched.

Routing of the questions: the clients do not need to know the pair. The custom actions of Rasa (every version of the
demo goes through Rasa: ARI -> Rasa -> action -> orchestrator) send POST /chat here, without "rag" and "llm"; the
orchestrator adds the active pair ("rag": "<rag>", or "llm": "<llm>" for a local model without RAG; nothing for
openai, the default of the LLM server) and forwards the request to the LLM server, which asks the RAG and generates.
A request that names "rag" or "llm" itself (e.g. the questions about the scene, "rag": false with the image) is
forwarded as it is. Without a pair loaded the request goes to the LLM server as it is (its default, ChatGPT).

Cluster of two Sparks (section cluster of servers.yaml with a host): every RAG stays loaded on its Spark, started by
run_servers.bash, so a load only chooses the active pair: it checks that the RAG answers (at its address of
llm.rag_servers) and that its engine serves its model, and stops nothing; /unload goes back to the default pair.

  GET  /health   {"status": "ok", "service": "orchestrator", "state", "active"}
  GET  /status   {"mode": "one pair|cluster", "state": "idle|loading|ready|failed", "active": {"llm", "rag"},
                  "requested", "error", "load_s", "ollama": [models in memory], "vllm": [models served] or null,
                  "rags": {name: {"running", "ready"}}, "llm_server": ok}
  POST /load     {"llm": "...", "rag": "...", "wait": true}: loads the pair. wait=false replies at once (state
                 loading, then GET /status). The same pair already ready: nothing to do. One load at a time: a
                 second request waits for the first
  POST /unload   {}: stops every RAG container, vLLM and the services, unloads every model of Ollama (cluster: back to
                 the default pair, nothing stopped)
  POST /chat     the request of POST /chat of the LLM server, with the active pair added: the reply of the LLM server
  POST /reset    {"conversation_id"}: forwarded to the LLM server (forgets the history)
Errors: 400 bad request (unknown RAG, backend...), 409 a load is running and wait=false, 502 the load failed; /chat
and /reset: the error of the LLM server, 502 if it does not answer.

The containers are started and stopped with the run.bash of the servers (rag/docker/run.bash,
ollama/docker/run.bash): in Docker the orchestrator has the socket of Docker and ari_servers at its path of the host.
Run: python -m orchestrator_server [--port ...] (PYTHONPATH: common and orchestrator).
"""
import json
import logging
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

from ari_servers.config import WORKSPACE, read_config_file
from ari_servers.http import HTTPError, HTTPService, setup_logging
from ari_servers.latency_log import mark

from . import config

log = logging.getLogger("orchestrator")


class LoadError(Exception):
    """The pair could not be loaded: the server replies 502."""


def http_json(url: str, body: dict = None, timeout: float = 5.0) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read() or b"{}")


class Orchestrator:

    def __init__(self, cfg: config.OrchestratorConfig):
        self.cfg = cfg
        self.root = WORKSPACE  # ari_servers, at the path of the host (the run.bash mount it in the containers)
        self.state, self.active, self.requested, self.error, self.load_s = "idle", {"llm": "", "rag": ""}, None, "", None
        self._load_lock = threading.Lock()  # one load at a time
        self._state_lock = threading.Lock()
        # cluster of two Sparks: every RAG stays loaded on its Spark, a load only chooses the pair (no stop, no load)
        cluster = read_config_file().get("cluster") or {}
        self.resident = bool(cluster.get("host"))
        if self.resident:
            log.info("cluster (second Spark %s): every RAG stays loaded, a load only chooses the pair", cluster["host"])

    # --- servers.yaml, scripts, containers

    def rag_names(self) -> list:
        return sorted(p.name for p in (self.root / "rag").iterdir() if (p / "environment.yml").is_file())

    def backend_names(self) -> list:
        """The backends of the LLM server: the `name = "..."` of the classes in llm/llm_server/backends (read as text:
        the orchestrator does not import the LLM server and its libraries)."""
        names = set()
        for path in (self.root / "llm" / "llm_server" / "backends").glob("*.py"):
            names.update(re.findall(r'^\s+name = "([a-z0-9_]+)"', path.read_text(), re.M))
        return sorted(names - {"abstract"})

    def rag_port(self, name: str) -> int:
        return int((read_config_file().get(f"rag_{name}") or {}).get("port", 8030))

    def script(self, *args, timeout: float = 120.0) -> str:
        """Runs a run.bash of ari_servers (path relative to ari_servers): its output, LoadError if it fails."""
        command = ["bash", str(self.root / args[0]), *args[1:]]
        try:
            done = subprocess.run(command, cwd=self.root, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise LoadError(f"{' '.join(args)}: no end after {timeout:.0f} s")
        if done.returncode != 0:
            raise LoadError(f"{' '.join(args)} failed: {(done.stderr or done.stdout).strip()[-400:]}")
        return done.stdout

    @staticmethod
    def container_running(name: str) -> bool:
        done = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True)
        return done.returncode == 0 and done.stdout.strip() == "true"

    def rag_url(self, name: str) -> str:
        """Address of a RAG server: localhost and its port; in the cluster the one of llm.rag_servers (the RAG may run
        on the second Spark)."""
        if self.resident:
            for item in str((read_config_file().get("llm") or {}).get("rag_servers", "")).split(","):
                key, _, url = item.partition("=")
                if key.strip() == name and url.strip():
                    return url.strip().rstrip("/")
        return f"http://localhost:{self.rag_port(name)}"

    def rag_health(self, name: str):
        try:
            return http_json(f"{self.rag_url(name)}/health", timeout=3)
        except (OSError, ValueError):
            return None

    def vllm_url(self) -> str:
        return str((read_config_file().get("vllm") or {}).get("url", "http://localhost:8001")).rstrip("/")

    def vllm_models(self, url: str = None):
        """Models served by vLLM (url: another engine, e.g. the one a RAG declares), None if it does not answer
        (container stopped or still starting)."""
        try:
            return [m["id"] for m in http_json(f"{(url or self.vllm_url()).rstrip('/')}/v1/models").get("data", [])]
        except (OSError, ValueError, KeyError):
            return None

    def stop_vllm(self):
        if self.container_running("vllm_server") or self.vllm_models() is not None:
            log.info("stopping vLLM")
            self.script("vllm/docker/run.bash", "stop", "engine")

    # services a RAG can declare in its /health ("services"): name -> (run.bash, its service, container, address)
    SERVICES = {"vllm_reranker": ("vllm/docker/run.bash", "reranker", "vllm_reranker", "vllm_reranker")}

    def service_url(self, name: str) -> str:
        section = self.SERVICES[name][3]
        return str((read_config_file().get(section) or {}).get("url", "http://localhost:8002")).rstrip("/")

    def service_ready(self, name: str) -> bool:
        try:
            return bool(http_json(f"{self.service_url(name)}/v1/models").get("data"))
        except (OSError, ValueError):
            return False

    def stop_services(self, keep=()):
        for name, (script, service, container, _) in self.SERVICES.items():
            if name not in keep and self.container_running(container):
                log.info("stopping %s", name)
                self.script(script, "stop", service)

    def start_service(self, name: str):
        """Starts a service and waits for it. A container that stops while starting (e.g. CUDA out of memory with a
        page cache of tens of GB) is started once more, after dropping the page cache of the models."""
        if name not in self.SERVICES:
            raise LoadError(f"unknown service {name} declared by the RAG: {sorted(self.SERVICES)}")
        script, service, container, _ = self.SERVICES[name]
        if self.service_ready(name):
            return
        for attempt in (1, 2):
            if not self.container_running(container):
                log.info("starting %s%s", name, "" if attempt == 1 else " (second attempt)")
                subprocess.run(["docker", "rm", "-f", container], capture_output=True)  # a stopped container
                self.drop_model_cache()
                self.script(script, "start", service)
            start = time.monotonic()
            while time.monotonic() - start < self.cfg.vllm_timeout:
                if self.service_ready(name):
                    return
                if not self.container_running(container):
                    break
                time.sleep(3)
            else:
                raise LoadError(f"{name} not ready after {self.cfg.vllm_timeout:.0f} s: bash {script} logs {service}")
            last = subprocess.run(["docker", "logs", "--tail", "1", container], capture_output=True, text=True)
            log.warning("%s stopped while starting: %s", container, (last.stderr or last.stdout).strip()[-200:])
        raise LoadError(f"{container} stopped while starting, twice: bash {script} logs {service}")

    def launch_vllm(self, model: str):
        """Starts the container of vLLM, without waiting for it (it loads while the RAG container starts)."""
        if model in (self.vllm_models() or []) or self.container_running("vllm_server"):
            return
        log.info("starting vLLM for %s", model)
        subprocess.run(["docker", "rm", "-f", "vllm_server"], capture_output=True)  # a stopped container
        self.drop_model_cache()
        self.script("vllm/docker/run.bash", "start", "engine")

    def start_vllm(self, model: str):
        """Starts vLLM (if needed) and waits until it serves the model: minutes (compile caches in ari-vllm-cache)."""
        if model in (self.vllm_models() or []):
            return
        self.launch_vllm(model)
        start = time.monotonic()
        while time.monotonic() - start < self.cfg.vllm_timeout:
            served = self.vllm_models()
            if served is not None:
                if model in served:
                    return
                raise LoadError(f"vLLM serves {served}, not {model}: served_model in the section vllm of servers.yaml")
            if not self.container_running("vllm_server"):
                raise LoadError("vllm_server stopped while starting: bash vllm/docker/run.bash logs")
            time.sleep(5)
        raise LoadError(f"vLLM not ready after {self.cfg.vllm_timeout:.0f} s: bash vllm/docker/run.bash logs")

    def ollama_models(self):
        """Models in memory in Ollama, None if it does not answer."""
        try:
            return [m["name"] for m in http_json(f"{self.cfg.ollama_url}/api/ps").get("models", [])]
        except (OSError, ValueError, KeyError):
            return None

    # --- steps of a load

    def stop_rags(self, keep: str = ""):
        for name in self.rag_names():
            if name != keep and self.container_running(f"rag_{name}"):
                log.info("stopping rag_%s", name)
                self.script("rag/docker/run.bash", "stop", name)

    def start_rag(self, name: str) -> dict:
        if not self.container_running(f"rag_{name}"):
            log.info("starting rag_%s", name)
            subprocess.run(["docker", "rm", "-f", f"rag_{name}"], capture_output=True)  # a stopped container
            self.script("rag/docker/run.bash", "start", name)
        start = time.monotonic()
        while time.monotonic() - start < self.cfg.rag_timeout:
            health = self.rag_health(name)
            if health and health.get("loaded"):
                return health
            if not self.container_running(f"rag_{name}"):
                raise LoadError(f"rag_{name} stopped while starting: bash rag/docker/run.bash logs {name}")
            time.sleep(3)
        raise LoadError(f"rag_{name} not ready after {self.cfg.rag_timeout:.0f} s")

    def ensure_ollama(self):
        if self.ollama_models() is None:
            log.info("starting Ollama")
            self.script("ollama/docker/run.bash", "start")
            for _ in range(30):
                if self.ollama_models() is not None:
                    return
                time.sleep(2)
            raise LoadError(f"Ollama does not answer at {self.cfg.ollama_url}")

    @staticmethod
    def meminfo_gb(key: str) -> float:
        """A field of /proc/meminfo in GB (the memory of the Spark is shared by CPU and GPU)."""
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) / 1e6
        return 0.0

    def available_gb(self) -> float:
        return self.meminfo_gb("MemAvailable")

    # files of the models (relative to ari_servers): their pages in the page cache count as "available" for Linux,
    # but not as free memory for CUDA. A model started with tens of GB of cache can fail (vLLM: CUDA out of memory)
    # or go to the CPU (Ollama: size_vram 0, answers in minutes)
    MODEL_DIRS = ("models/ollama", "models/vllm", "models/rag", "models/whisper")

    def drop_model_cache(self):
        """Drops the pages of the model files from the page cache (posix_fadvise DONTNEED, no root needed). The models
        already loaded keep their own memory: only the copies of their files in the cache go away."""
        start, free, files = time.monotonic(), self.meminfo_gb("MemFree"), 0
        for name in self.MODEL_DIRS:
            for directory, _, names in os.walk(self.root / name):
                for file_name in names:
                    try:
                        fd = os.open(os.path.join(directory, file_name), os.O_RDONLY)
                    except OSError:
                        continue
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        files += 1
                    except OSError:
                        pass
                    finally:
                        os.close(fd)
        log.info("page cache of the models dropped (%d files, %.1f s): free memory %.0f -> %.0f GB", files,
                 time.monotonic() - start, free, self.meminfo_gb("MemFree"))

    def rag_generator_backend(self, rag: str) -> str:
        """generator_backend of the section rag_<name> of servers.yaml: known before the RAG container answers."""
        return str((read_config_file().get(f"rag_{rag}") or {}).get("generator_backend", ""))

    def unload_models(self, keep: str = "", timeout: float = 60.0):
        unloaded = [m for m in self.ollama_models() or [] if m != keep]
        for model in unloaded:
            log.info("unloading %s from Ollama", model)
            http_json(f"{self.cfg.ollama_url}/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        if not unloaded:
            return
        # keep_alive 0 replies at once, the runner frees the memory seconds later: wait for it, or the next step
        # (vllm/docker/run.bash checks the free memory) would fail
        start = time.monotonic()
        while time.monotonic() - start < timeout and set(unloaded) & set(self.ollama_models() or []):
            time.sleep(0.5)
        previous = self.available_gb()
        while time.monotonic() - start < timeout:
            time.sleep(1.0)
            now = self.available_gb()
            if now - previous < 0.5:  # stable: the memory is free
                break
            previous = now
        log.info("Ollama unloaded in %.1f s, %.0f GB available", time.monotonic() - start, self.available_gb())

    def ollama_gpu_share(self, model: str, url: str = None) -> float:
        """Share of the model of Ollama in the memory of the GPU (size_vram / size of /api/ps), 0 if not loaded.
        url: another Ollama (cluster: the one a RAG declares), default ollama_url."""
        try:
            for m in http_json(f"{(url or self.cfg.ollama_url).rstrip('/')}/api/ps").get("models", []):
                if m.get("name") == model and m.get("size"):
                    return m.get("size_vram", 0) / m["size"]
        except (OSError, ValueError):
            pass
        return 0.0

    def load_model(self, model: str, options: dict):
        """Loads the model in Ollama with the context of its requests (another num_ctx would load it again). It must
        be all on the GPU: Ollama puts it on the CPU, without errors, when CUDA sees too little free memory (page
        cache): then it is unloaded and loaded once more after dropping the cache."""
        body = {"model": model, "keep_alive": self.cfg.keep_alive}
        if options.get("num_ctx"):
            body["options"] = {"num_ctx": int(options["num_ctx"])}
        for attempt in (1, 2):
            if self.ollama_gpu_share(model) < 0.99:
                self.drop_model_cache()
            log.info("loading %s in Ollama (%s)%s", model, body.get("options", {}),
                     "" if attempt == 1 else " (second attempt)")
            try:
                http_json(f"{self.cfg.ollama_url}/api/generate", body, timeout=self.cfg.model_timeout)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                raise LoadError(f"Ollama could not load {model} (bash ollama/docker/run.bash pull {model}): {detail}")
            except OSError as e:
                raise LoadError(f"Ollama could not load {model}: {e}")
            share = self.ollama_gpu_share(model)
            if share >= 0.99:
                return
            log.warning("%s loaded with %.0f%% on the GPU: unloading it", model, 100 * share)
            self.unload_models()
        raise LoadError(f"Ollama loaded {model} with only {100 * share:.0f}% on the GPU, twice: too little free memory, "
                        f"or Ollama lost the GPU (after a systemctl daemon-reload: `docker exec ollama_server "
                        f"nvidia-smi` fails), then `docker restart ollama_server`")

    # --- requests

    def check(self, llm: str, rag: str):
        if not llm and not rag:
            raise HTTPError(400, "give llm (<backend>:<model>) and/or rag (<name>)")
        if rag and rag not in self.rag_names():
            raise HTTPError(400, f"unknown RAG {rag}: {self.rag_names()}")
        if llm:
            backend, _, model = llm.partition(":")
            if not model or backend not in self.backend_names():
                raise HTTPError(400, f"llm must be <backend>:<model>, backend one of {self.backend_names()} "
                                     f"(got {llm!r})")

    def _load_pair(self, llm: str, rag: str) -> str:
        """One Spark: loads the pair, stopping the previous one. Returns the llm of the pair (the generator of the RAG)."""
        options, services = {}, []
        # first free the memory: the other RAGs, and vLLM when the pair does not use it
        self.stop_rags(keep=rag)
        if not rag:
            self.stop_services()
        if llm and not llm.startswith("vllm:"):
            self.stop_vllm()
        # a RAG that answers with vLLM: vLLM starts now, while the RAG container starts (minutes both)
        if rag and self.rag_generator_backend(rag) == "vllm" and (not llm or llm.startswith("vllm:")):
            if self.ollama_models() is not None:
                self.unload_models()
            vllm_model = (read_config_file().get("vllm") or {}).get("served_model", "qwen3.6-nvfp4")
            self.launch_vllm(llm.partition(":")[2] or vllm_model)
        if rag:
            health = self.start_rag(rag)
            services = list(health.get("services") or [])
            self.stop_services(keep=services)
            generator = health.get("generator") or {}
            pair_llm = f"{generator.get('backend')}:{generator.get('model')}"
            if llm and llm != pair_llm:
                raise LoadError(f"RAG {rag} answers with {pair_llm}, not {llm}: give only rag, or change "
                                f"generator_model in rag_{rag} of servers.yaml")
            llm, options = pair_llm, generator.get("options") or {}
        backend, _, model = llm.partition(":")
        if backend != "vllm":
            self.stop_vllm()
        if backend == "ollama":
            self.ensure_ollama()
        if self.ollama_models() is not None:
            self.unload_models(keep=model if backend == "ollama" else "")
        if backend == "ollama":
            self.load_model(model, options)
        elif backend == "vllm":
            self.start_vllm(model)
        for name in services:
            self.start_service(name)
        return llm

    def _choose_resident(self, llm: str, rag: str) -> str:
        """Cluster: every RAG is already loaded on its Spark. Checks the chosen one (it answers, its engine serves its
        model) and returns the llm of the pair; nothing is stopped or loaded."""
        if not rag:
            if not llm.startswith("openai:"):
                raise LoadError(f"cluster: the local models are those of the RAGs, give a rag or openai:<model> "
                                f"(got {llm})")
            return llm
        health = self.rag_health(rag)
        if not health or not health.get("loaded"):
            raise LoadError(f"rag_{rag} does not answer at {self.rag_url(rag)}: bash run_servers.bash start "
                            f"(central Spark)")
        generator = health.get("generator") or {}
        pair_llm = f"{generator.get('backend')}:{generator.get('model')}"
        if llm and llm != pair_llm:
            raise LoadError(f"RAG {rag} answers with {pair_llm}, not {llm}: give only rag")
        backend, model = generator.get("backend"), generator.get("model")
        url = str((generator.get("options") or {}).get("url") or "")
        if backend == "ollama" and self.ollama_gpu_share(model, url.replace("://localhost", "://127.0.0.1") or None) < 0.99:
            raise LoadError(f"{model} not in memory in Ollama ({url or self.cfg.ollama_url}): bash run_servers.bash "
                            f"start loads it")
        if backend == "vllm" and model not in (self.vllm_models(url or None) or []):
            raise LoadError(f"vLLM ({url or self.vllm_url()}) does not serve {model}: bash run_servers.bash start")
        return pair_llm

    def load(self, llm: str, rag: str):
        with self._load_lock:
            # the same pair already in memory: nothing to do (without llm, the rag decides the model)
            if self.state == "ready" and rag == self.active["rag"] and llm in ("", self.active["llm"]) \
                    and self._still_loaded():
                return
            with self._state_lock:
                self.state, self.requested, self.error = "loading", {"llm": llm, "rag": rag}, ""
            start = time.monotonic()
            mark("orchestrator", "load", llm=llm, rag=rag)
            try:
                llm = self._choose_resident(llm, rag) if self.resident else self._load_pair(llm, rag)
            except LoadError as e:
                with self._state_lock:
                    self.state, self.error, self.load_s = "failed", str(e), round(time.monotonic() - start, 1)
                log.error("load of %s failed: %s", {"llm": llm, "rag": rag}, e)
                mark("orchestrator", "failed", llm=llm, rag=rag, error=e)
                raise
            with self._state_lock:
                self.state, self.active, self.load_s = "ready", {"llm": llm, "rag": rag}, round(time.monotonic() - start, 1)
            log.info("ready: %s in %.1f s", self.active, self.load_s)
            mark("orchestrator", "ready", llm=llm, rag=rag, load_s=self.load_s)

    def _still_loaded(self) -> bool:
        """The active pair is still in memory (Ollama unloads a model after keep_alive, a container can stop)."""
        llm, rag = self.active["llm"], self.active["rag"]
        if self.resident:  # cluster: checked again by _choose_resident at every load (a few ms)
            return False
        if rag:
            health = self.rag_health(rag) or {}
            if not health.get("loaded") or not all(self.service_ready(n) for n in health.get("services") or []):
                return False
        backend, _, model = llm.partition(":")
        if backend == "ollama":
            return model in (self.ollama_models() or [])
        if backend == "vllm":
            return model in (self.vllm_models() or [])
        return True

    def unload(self):
        if self.resident:  # cluster: nothing is stopped, the default pair is active again
            with self._load_lock, self._state_lock:
                self.state, self.active, self.requested, self.error = "idle", {"llm": "", "rag": ""}, None, ""
            mark("orchestrator", "unload")
            if self.cfg.default_llm or self.cfg.default_rag:
                try:
                    self.load(self.cfg.default_llm, self.cfg.default_rag)
                except LoadError:
                    pass  # in /status: state failed, error
            return
        with self._load_lock:
            self.stop_rags()
            self.stop_services()
            self.stop_vllm()
            if self.ollama_models() is not None:
                self.unload_models()
            with self._state_lock:
                self.state, self.active, self.requested, self.error = "idle", {"llm": "", "rag": ""}, None, ""
            mark("orchestrator", "unload")

    def status(self) -> dict:
        rags = {}
        for name in self.rag_names():
            # cluster: the RAG may run on the second Spark, asked at its address
            running = self.resident or self.container_running(f"rag_{name}")
            health = self.rag_health(name) if running else None
            rags[name] = {"running": health is not None, "ready": bool(health and health.get("loaded"))}
        try:
            llm_server = http_json(f"{self.cfg.llm_url}/health", timeout=3).get("status") == "ok"
        except (OSError, ValueError):
            llm_server = False
        with self._state_lock:
            return {"mode": "cluster" if self.resident else "one pair",
                    "state": self.state, "active": dict(self.active), "requested": self.requested, "error": self.error,
                    "load_s": self.load_s, "ollama": self.ollama_models(), "vllm": self.vllm_models(),
                    "services": {name: self.service_ready(name) for name in self.SERVICES}, "rags": rags,
                    "llm_server": llm_server}

    # --- routing of the questions (the custom actions of Rasa)

    def route(self, data: dict) -> dict:
        """The request of POST /chat with the active pair: "rag" of the pair, or "llm" for a local model without RAG
        (openai: the default of the LLM server, nothing to add). A request that names rag or llm itself, or no pair
        ready, goes as it is."""
        with self._state_lock:
            ready, active = self.state == "ready", dict(self.active)
        if not ready or "rag" in data or "llm" in data:
            return data
        if active["rag"]:
            return {**data, "rag": active["rag"]}
        if active["llm"] and not active["llm"].startswith("openai:"):
            return {**data, "llm": active["llm"]}
        return data

    def forward(self, path: str, body: dict) -> dict:
        """POST to the LLM server: its reply, or its error (HTTPError with its code; 502 if it does not answer)."""
        request = urllib.request.Request(f"{self.cfg.llm_url.rstrip('/')}{path}", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.cfg.chat_timeout) as reply:
                return json.loads(reply.read() or b"{}")
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            try:
                detail = json.loads(detail).get("error", detail)
            except (ValueError, AttributeError):
                pass
            raise HTTPError(e.code, f"LLM server: {detail}")
        except (OSError, ValueError) as e:
            raise HTTPError(502, f"LLM server at {self.cfg.llm_url} not reachable: {e}")


class OrchestratorService(HTTPService):

    def __init__(self, orchestrator: Orchestrator):
        super().__init__("orchestrator", orchestrator.cfg.host, orchestrator.cfg.port)
        self.orchestrator = orchestrator
        self.add_route("GET", "/status", lambda request: self.orchestrator.status())
        self.add_route("POST", "/load", self.load)
        self.add_route("POST", "/unload", self.unload)
        self.add_route("POST", "/chat", self.chat)
        self.add_route("POST", "/reset", lambda request: self.orchestrator.forward("/reset", request.read_json()))

    def chat(self, request) -> dict:
        """A question of the custom actions of Rasa: forwarded to the LLM server with the active pair."""
        data = request.read_json(64 * 1024 * 1024)  # the questions about the scene can carry an image (base64)
        routed = self.orchestrator.route(data)
        start = time.perf_counter()
        reply = self.orchestrator.forward("/chat", routed)
        mark("orchestrator", "chat", client=request.client_address[0], rag=routed.get("rag"), llm=routed.get("llm"),
             total_s=round(time.perf_counter() - start, 4))
        return reply

    def health(self) -> dict:
        return {"state": self.orchestrator.state, "active": self.orchestrator.active}

    def load(self, request) -> dict:
        data = request.read_json()
        llm, rag = str(data.get("llm") or "").strip(), str(data.get("rag") or "").strip()
        self.orchestrator.check(llm, rag)
        if not data.get("wait", True):
            if self.orchestrator.state == "loading":
                raise HTTPError(409, f"a load is running: {self.orchestrator.requested} (GET /status)")
            threading.Thread(target=self._load_quietly, args=(llm, rag), daemon=True).start()
            time.sleep(0.2)  # the thread takes the state
            return self.orchestrator.status()
        try:
            self.orchestrator.load(llm, rag)
        except LoadError as e:
            raise HTTPError(502, str(e))
        return self.orchestrator.status()

    def _load_quietly(self, llm, rag):
        try:
            self.orchestrator.load(llm, rag)
        except LoadError:
            pass  # in /status: state failed, error

    def unload(self, request) -> dict:
        self.orchestrator.unload()
        return self.orchestrator.status()


def main(argv=None):
    setup_logging()
    cfg = config.load(argv)
    orchestrator = Orchestrator(cfg)
    service = OrchestratorService(orchestrator)
    if cfg.default_llm or cfg.default_rag:  # the default pair, in the background: the server answers meanwhile
        orchestrator.check(cfg.default_llm, cfg.default_rag)
        threading.Thread(target=service._load_quietly, args=(cfg.default_llm, cfg.default_rag), daemon=True).start()
    service.serve_forever()


if __name__ == "__main__":
    main()
