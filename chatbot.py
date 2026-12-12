"""CamStart chatbot: session history, optional RAG, generation with a local open-source LLM, JSON logging.

The LLM (Qwen2.5-1.5B-Instruct, 4-bit Q4_K_M) is served by Ollama; this module talks to it over HTTP
(POST /api/chat). Everything experimental (model, prompt, RAG on/off, KB folders, few-shot, decoding)
comes from a YAML config, so changing condition never requires a code edit.
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path

import requests
import yaml

LOG_DIR = Path(__file__).parent / "logs"
OLLAMA_URL = "http://localhost:11434"
MODEL_LABEL = "Qwen2.5-1.5B-Instruct (Q4_K_M, Ollama)"


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("model", "qwen2.5:1.5b")
    cfg.setdefault("model_label", MODEL_LABEL)
    cfg.setdefault("ollama_url", OLLAMA_URL)
    cfg.setdefault("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    cfg.setdefault("seed", 42)
    cfg.setdefault("temperature", 0)
    cfg.setdefault("top_p", None)          # optional; only used for the sampling variance check
    cfg.setdefault("max_new_tokens", 300)
    cfg.setdefault("num_ctx", 4096)
    cfg.setdefault("history_window", 6)
    cfg.setdefault("rag", {})
    cfg["rag"].setdefault("enabled", False)
    cfg["rag"].setdefault("top_k", 3)
    cfg["rag"].setdefault("kb_dirs", ["kb/current"])
    cfg.setdefault("fewshot", [])
    cfg["system_prompt"] = cfg["system_prompt"].strip()
    return cfg


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def fewshot_messages(fewshot: list[dict]) -> list[dict]:
    """Flatten the config's few-shot list into chat messages.

    Each item is either a single exchange ``{user: ..., assistant: ...}`` or a multi-turn exchange
    ``{messages: [{role: user, content: ...}, {role: assistant, content: ...}, ...]}``.
    """
    msgs: list[dict] = []
    for ex in fewshot or []:
        if "messages" in ex:
            for m in ex["messages"]:
                if m["role"] not in ("user", "assistant"):
                    raise ValueError(f"few-shot role must be user/assistant, got {m['role']!r}")
                msgs.append({"role": m["role"], "content": m["content"].strip()})
        else:
            msgs.append({"role": "user", "content": ex["user"].strip()})
            msgs.append({"role": "assistant", "content": ex["assistant"].strip()})
    return msgs


class OllamaUnavailable(RuntimeError):
    pass


class LLM:
    """Thin Ollama client so one connection/model can be shared by many Chatbot instances."""

    def __init__(self, model: str = "qwen2.5:1.5b", base_url: str = OLLAMA_URL, num_ctx: int = 4096,
                 timeout: int = 300):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.ollama_version = self._get_version()

    def _unreachable(self, exc: Exception) -> OllamaUnavailable:
        return OllamaUnavailable(
            f"Cannot reach Ollama at {self.base_url} ({exc.__class__.__name__}). "
            "Start Ollama (open the Ollama app) or run `ollama serve`, then `ollama pull "
            f"{self.model}`.")

    def _get_version(self) -> str:
        try:
            r = requests.get(f"{self.base_url}/api/version", timeout=10)
            r.raise_for_status()
            return r.json().get("version", "unknown")
        except requests.exceptions.RequestException as e:
            raise self._unreachable(e) from e

    def generate(self, messages: list[dict], max_new_tokens: int, temperature: float, seed: int,
                 top_p: float | None = None) -> str:
        options = {"temperature": temperature, "seed": seed,
                   "num_predict": max_new_tokens, "num_ctx": self.num_ctx}
        if top_p is not None:
            options["top_p"] = top_p
        try:
            r = requests.post(f"{self.base_url}/api/chat", json={
                "model": self.model, "messages": messages, "stream": False, "options": options,
            }, timeout=self.timeout)
        except requests.exceptions.RequestException as e:
            raise self._unreachable(e) from e
        if r.status_code != 200:
            raise RuntimeError(f"Ollama returned HTTP {r.status_code}: {r.text[:300]} "
                               f"(is the model pulled? `ollama pull {self.model}`)")
        return r.json()["message"]["content"].strip()


class Chatbot:
    def __init__(self, config: dict | str | Path, llm: LLM | None = None, retriever=None,
                 log_dir: str | Path | None = None, verbose: bool = False):
        self.cfg = load_config(config) if isinstance(config, (str, Path)) else config
        self.llm = llm or LLM(self.cfg["model"], self.cfg["ollama_url"], self.cfg["num_ctx"])
        self.retriever = retriever
        if self.cfg["rag"]["enabled"] and self.retriever is None:
            from retriever import Retriever
            self.retriever = Retriever(self.cfg["embedding_model"], self.cfg["rag"]["kb_dirs"])
        self.log_dir = Path(log_dir) if log_dir else LOG_DIR
        self.verbose = verbose
        self.history: list[dict] = []
        self.session_id = ""
        self.log_stem = ""
        self.log: dict = {}
        self.new_session()

    # ------------------------------------------------------------------ sessions
    def new_session(self, session_id: str | None = None, log_stem: str | None = None) -> str:
        """Start a fresh session. History is wiped: nothing is remembered across sessions (O2).

        log_stem: file name (without .json) for the log; defaults to the session id.
        """
        self.history = []
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        self.session_id = session_id or f"{self.cfg['name']}_{stamp}_{uuid.uuid4().hex[:4]}"
        self.log_stem = log_stem or self.session_id
        self.log = {
            "session_id": self.session_id,
            "config": self.cfg["name"],
            "model": self.cfg["model_label"],
            "model_tag": self.cfg["model"],
            "ollama_version": self.llm.ollama_version,
            "seed": self.cfg["seed"],
            "temperature": self.cfg["temperature"],
            "top_p": self.cfg["top_p"],
            "max_new_tokens": self.cfg["max_new_tokens"],
            "num_ctx": self.cfg["num_ctx"],
            "history_window": self.cfg["history_window"],
            "rag": self.cfg["rag"],
            "system_prompt": self.cfg["system_prompt"],
            "fewshot_messages": len(fewshot_messages(self.cfg["fewshot"])),
            "started": now_iso(),
            "turns": [],
        }
        return self.session_id

    # ------------------------------------------------------------------ prompt building
    def _retrieve(self, user_msg: str):
        if not self.cfg["rag"]["enabled"]:
            return []
        # Retrieval query = previous user message + current one, so short follow-ups
        # ("what about for my partner?") still retrieve the right topic.
        prev_user = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), "")
        query = f"{prev_user} {user_msg}".strip()
        return self.retriever.search(query, self.cfg["rag"]["top_k"])

    def _build_messages(self, user_msg: str, hits) -> list[dict]:
        msgs = [{"role": "system", "content": self.cfg["system_prompt"]}]
        msgs.extend(fewshot_messages(self.cfg["fewshot"]))
        window = self.history[-2 * self.cfg["history_window"]:]
        msgs.extend(window)
        if hits:
            ctx = "\n".join(f"{i}. {c.as_context()}" for i, (c, _) in enumerate(hits, 1))
            content = (f"Context from the CamStart knowledge base:\n{ctx}\n\n"
                       f"Student message: {user_msg}")
        else:
            content = user_msg
        msgs.append({"role": "user", "content": content})
        return msgs

    # ------------------------------------------------------------------ main entry point
    def reply(self, user_msg: str) -> str:
        user_ts = now_iso()
        hits = self._retrieve(user_msg)
        messages = self._build_messages(user_msg, hits)
        t0 = time.perf_counter()
        bot = self.llm.generate(messages, self.cfg["max_new_tokens"], self.cfg["temperature"],
                                self.cfg["seed"], self.cfg["top_p"])
        latency = time.perf_counter() - t0
        bot_ts = now_iso()

        # history stores the raw user text (not the injected context) to keep the window small
        self.history.append({"role": "user", "content": user_msg})
        self.history.append({"role": "assistant", "content": bot})

        self.log["turns"].append({
            "user_timestamp": user_ts,
            "timestamp": bot_ts,
            "user": user_msg,
            "bot": bot,
            "retrieved": [c.chunk_id for c, _ in hits],
            "retrieved_files": [c.file for c, _ in hits],
            "retrieved_meta": [c.meta() for c, _ in hits],
            "retrieval_scores": [round(s, 4) for _, s in hits],
            "latency_s": round(latency, 2),
        })
        self._write_log()
        if self.verbose:
            print(f"{user_ts[11:]} User: {user_msg}")
            print(f"{bot_ts[11:]} Bot: {bot}")
        return bot

    def _write_log(self) -> Path:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{self.log_stem}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.log, f, indent=2, ensure_ascii=False)
        return path
