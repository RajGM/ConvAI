"""CamStart chatbot: session history, optional RAG, generation with a local open-source LLM, JSON logging.

Everything experimental (model, prompt, RAG on/off, few-shot, decoding) comes from a YAML config,
so changing condition never requires a code edit.
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path

import yaml

LOG_DIR = Path(__file__).parent / "logs"


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("seed", 42)
    cfg.setdefault("temperature", 0)
    cfg.setdefault("max_new_tokens", 300)
    cfg.setdefault("history_window", 6)
    cfg.setdefault("dtype", "float32")
    cfg.setdefault("rag", {"enabled": False, "top_k": 3})
    cfg.setdefault("fewshot", [])
    cfg["system_prompt"] = cfg["system_prompt"].strip()
    return cfg


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class LLM:
    """Thin wrapper so one loaded model can be shared by many Chatbot instances."""

    def __init__(self, model_name: str, dtype: str = "float32"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=getattr(torch, dtype))
        self.model.eval()

    def generate(self, messages: list[dict], max_new_tokens: int, temperature: float, seed: int) -> str:
        torch = self.torch
        torch.manual_seed(seed)  # re-seeded every turn so output never depends on run order
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.eos_token_id)
        if temperature and temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature)
        else:  # greedy decoding => deterministic
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            out = self.model.generate(**inputs, **kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class Chatbot:
    def __init__(self, config: dict | str | Path, llm: LLM | None = None, retriever=None,
                 log_dir: str | Path | None = None, verbose: bool = False):
        self.cfg = load_config(config) if isinstance(config, (str, Path)) else config
        self.llm = llm or LLM(self.cfg["model"], self.cfg["dtype"])
        self.retriever = retriever
        if self.cfg["rag"]["enabled"] and self.retriever is None:
            from retriever import Retriever
            self.retriever = Retriever(self.cfg["embedding_model"])
        self.log_dir = Path(log_dir) if log_dir else LOG_DIR
        self.verbose = verbose
        self.history: list[dict] = []
        self.session_id = ""
        self.log: dict = {}
        self.new_session()

    # ------------------------------------------------------------------ sessions
    def new_session(self, session_id: str | None = None) -> str:
        """Start a fresh session. History is wiped: nothing is remembered across sessions (O2)."""
        self.history = []
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        self.session_id = session_id or f"{self.cfg['name']}_{stamp}_{uuid.uuid4().hex[:4]}"
        self.log = {
            "session_id": self.session_id,
            "config": self.cfg["name"],
            "model": self.cfg["model"].split("/")[-1],
            "seed": self.cfg["seed"],
            "temperature": self.cfg["temperature"],
            "history_window": self.cfg["history_window"],
            "rag": self.cfg["rag"],
            "system_prompt": self.cfg["system_prompt"],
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
        for ex in self.cfg["fewshot"]:
            msgs.append({"role": "user", "content": ex["user"]})
            msgs.append({"role": "assistant", "content": ex["assistant"]})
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
        bot = self.llm.generate(messages, self.cfg["max_new_tokens"],
                                self.cfg["temperature"], self.cfg["seed"])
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
        path = self.log_dir / f"{self.session_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.log, f, indent=2, ensure_ascii=False)
        return path
