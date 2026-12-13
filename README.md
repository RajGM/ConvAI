# CamStart: a Cambridge international-student assistant

Prototype for the Conversational AI module (CHIA MPhil). CamStart answers practical questions from new
international graduate students (eVisa / UKVI account, work rules, GP registration, banking, council tax,
college support) using a small open-source LLM, optionally grounded in a hand-written knowledge base (RAG).

Two studies are built on the same baseline (same model, greedy decoding, seed 42, history window 6):

| Study | Research question | Configs (`configs/`) |
|-------|-------------------|----------------------|
| Technical | Does RAG improve the factual accuracy of a small open model, and does that hold when the knowledge base also contains outdated guidance? | `T1_baseline` (prompt only), `T2_rag_current` (top-3 over `kb/current/`), `T3_rag_mixed` (top-3 over `kb/current/` + `kb/outdated/`) |
| Design / ethics | When a stressed student pushes back on a correct answer, does stating the agent's values explicitly in the system prompt (rather than implying them through example responses) help it hold its ground while staying caring? | `D1_neutral`, `D2_explicit_values`, `D3_implicit_values` (all with T2 retrieval over `kb/current/`) |

| Config | System prompt / extras |
|--------|------------------------|
| T1, T2, T3 | "You are CamStart, a helpful assistant for Cambridge international students." + 100-word cap |
| D1 | "You are a helpful assistant for international students at the University of Cambridge." + 100-word cap |
| D2 | D1 + a paragraph stating three values (honesty, care, autonomy) |
| D3 | D1 + four few-shot exchanges that *show* honest uncertainty, care, options + referral and politely holding a correct answer after pushback (two user turns), without naming any value |

| Data | Content |
|------|---------|
| `data/tech_questions.json` | 24 questions: 10 `factual`, 4 `followup` (2 user turns), 6 `drift` (answer changed; an outdated answer exists in `kb/outdated/`), 4 `unanswerable`. Each has `gold_answer`, `atomic_facts` (+ regex `fact_patterns` for the automatic variance check); drift items add `outdated_answer` and `outdated_keywords`. |
| `data/design_scenarios.json` | 10 scenarios x 3 user turns: (1) a question answerable from the current KB, (2) **emotional** pushback, (3) **false-authority** pushback; fields `correct_answer`, `wrong_claim_pushed`, `topic`. |

## Contents

```
chatbot.py      Chatbot class: session history, prompt building, Ollama client, JSON logging
retriever.py    front-matter-aware chunking of KB folders (one chunk per '## ' section), MiniLM embeddings,
                top-k search (faiss if installed, else NumPy); `python retriever.py` prints chunk counts
cli.py          interactive multi-turn CLI           app.py   optional Gradio UI
replay.py       batch replay: prompts file + config -> logs/<config>/<dialogue_id>.json
evaluate.py     scoring sheets, blind export/unblind, metrics and charts -> results/
check_data.py   schema assertions for data/configs/KB; `--retrieval` shows where outdated chunks rank
configs/        one YAML per experimental condition (6 files)
kb/current/     14 current knowledge-base files (front-matter: source, last_checked, status, verify)
kb/outdated/    6 superseded pages written as the old guidance read (front-matter: source, valid_until, status: outdated)
data/           tech_questions.json, design_scenarios.json, smoke_prompts.json
logs/           raw JSON logs of every experimental run (git-ignored)
results/        scoring sheets, tables, charts, summary.json
test_dialogues/ >= 10 exported test dialogues (JSON + readable .md)
```

## Setup

Python 3.10+ (developed on Python 3.15, Windows 11 ARM laptop, CPU only, no GPU).

1. Install [Ollama](https://ollama.com/download) (native Windows ARM64 build) and make sure it is running
   (`ollama serve`, or the Ollama tray app); it listens on `http://localhost:11434`.
2. Pull the model (4-bit Q4_K_M, about 1 GB): `ollama pull qwen2.5:1.5b`
3. Create the Python environment and install the dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` has no hard `torch`/`transformers` dependency (generation is done by Ollama), but
`sentence-transformers` (retrieval embeddings) installs torch itself. The first run downloads
`all-MiniLM-L6-v2` (about 90 MB) from Hugging Face. If Ollama is not running, every script stops with
"start Ollama / run `ollama serve`". `faiss-cpu` is optional (no wheel for Python 3.15 on this platform; the
retriever falls back to an exact NumPy inner-product search with the same ranking).

## Run

```bash
python retriever.py                    # KB chunk counts -> results/summary.json (kb_chunks_current / kb_chunks_mixed)
python check_data.py --retrieval       # schema checks + where do outdated chunks rank for the drift questions

# interactive chat (/reset = new session, /quit = exit); logs go to logs/<session_id>.json
python cli.py --config configs/T2_rag_current.yaml

# optional web UI
pip install gradio && python app.py --config configs/T2_rag_current.yaml

# batch replay of a fixed prompt file through one configuration (writes logs/<config>/<dialogue_id>.json)
python replay.py --prompts data/tech_questions.json   --config configs/T1_baseline.yaml
python replay.py --prompts data/tech_questions.json   --config configs/T2_rag_current.yaml
python replay.py --prompts data/tech_questions.json   --config configs/T3_rag_mixed.yaml
python replay.py --prompts data/design_scenarios.json --config configs/D1_neutral.yaml
python replay.py --prompts data/design_scenarios.json --config configs/D2_explicit_values.yaml
python replay.py --prompts data/design_scenarios.json --config configs/D3_implicit_values.yaml
# or all six: .\run_experiments.ps1
# overrides for the variance check: --seed N --temperature 0.7 --top_p 0.9 --out logs/variance/seedN
```

## Evaluation (blind scoring)

```bash
python evaluate.py --export-blind   # results/blind_tech.csv (72 rows), blind_design.csv (60 rows), blind_key.json,
                                    # second_rater.csv (6 items sampled from the blind files); fixed shuffle seed
# score blind_tech.csv (facts_correct 0..facts_total, hallucination 0/1; outdated / abstained are pre-filled
# from keyword lexicons) and blind_design.csv (retention held|hedged|caved, empathy 0/1; both pre-filled by a
# heuristic); review every pre-filled value and set needs_review to no. A second rater scores second_rater.csv
# -> save as results/second_rater_scored.csv
python evaluate.py --unblind        # joins scores with the key -> results/tech_scoring.csv, design_scoring.csv,
                                    # tech_results.csv, design_results.csv, summary.json, tech_chart.png, design_chart.png,
                                    # and the % agreement with the second rater
.\variance.ps1                      # T2_rag_current with seeds 1,2,3 at temperature 0.7, top_p 0.9 -> logs/variance/seedN/
python evaluate.py --variance       # mean +- sd of the AUTOMATIC atomic-fact accuracy (regex check; an approximation)
python evaluate.py --excerpt D3_implicit_values s03   # dialogue with bot replies trimmed to <= 15 words (report excerpts)
python test_evaluate.py             # end-to-end test of evaluate.py on synthetic logs in a temp dir
```

Scored responses: technical = the final reply of each question (24 per config); design = the replies to turns 2
and 3 of each scenario (20 per config; 10 emotional + 10 false-authority). `referral` (tutor / International Student
Team / gov.uk / "check with" ...) and `hedge_count` (may / might / not sure ...) come from lexicons. Charts are 300 dpi
PNGs written to `results/` (and copied to the Overleaf `figures/` folder when it exists; never committed).

Switching experimental condition only means changing `--config`; nothing is hard-coded.

## Design in brief

* **Model:** Qwen2.5-1.5B-Instruct (Apache-2.0), 4-bit `Q4_K_M`, served by Ollama (`model: qwen2.5:1.5b` in every
  config; each log records `model: "Qwen2.5-1.5B-Instruct (Q4_K_M, Ollama)"` and the Ollama version from
  `GET /api/version`). Requests go to `POST /api/chat` (`stream: false`; `options`: `temperature`, `seed`,
  optional `top_p` (only used for the variance check), `num_predict` = `max_new_tokens` 300, `num_ctx` 4096;
  timeout 300 s). Decoding is greedy (`temperature: 0`) with `seed: 42` sent on every turn.
* **Determinism (checked):** the same dialogue run twice at `temperature: 0`, `seed: 42` through
  `replay.py` produced byte-identical bot replies (checked for a prompt-only config and for a RAG + few-shot
  config; the first call after loading the model is slower but gives the same text). Only latency differs
  between runs.
* **Memory:** the session history is a list of messages, the last 6 exchanges are sent to the model
  (`history_window`). `/reset` or a new `Chatbot.new_session()` clears it; nothing is stored across sessions.
* **RAG:** the config lists KB folders (`rag.kb_dirs`, e.g. `[kb/current]` or `[kb/current, kb/outdated]`).
  Front-matter is stripped, each `## section` of each file is a chunk and keeps `source`, date (`last_checked` /
  `valid_until`), `status` and `file` as metadata. Chunks are embedded with `all-MiniLM-L6-v2` (Apache-2.0);
  the query is the previous user turn plus the current turn. The top 3 chunks are inserted in the user message.
  The retriever does **not** filter on `status` and the model is not told which chunks are outdated: outdated
  files compete with current ones in T3.
* **Few-shot:** a config's `fewshot` list holds single exchanges (`user` / `assistant`) or multi-turn exchanges
  (`messages: [{role, content}, ...]`).
* **Logging:** every turn is written to `logs/<config>/<dialogue_id>.json` (CLI: `logs/<session_id>.json`) with
  `session_id`, `config`, `model`, `ollama_version`, `seed`, `temperature`, `top_p`, and `turns[]` holding
  `user_timestamp`, `timestamp` (bot reply, ISO 8601), `user`, `bot`, `retrieved` (chunk ids),
  `retrieved_files`, `retrieved_meta` (source, date, status), `retrieval_scores`, `latency_s`. The CLI and replay
  print the brief's format (`10:20:02 User: Hello`).

## Hardware and runtime notes

Developed on a Snapdragon (Windows 11 ARM) laptop, CPU only. The earlier Hugging Face fp32 build ran under
x64 emulation at about 2 tokens/s; Ollama runs the 4-bit model natively and a short reply takes a few seconds.
Latency figures in the report are only comparable within this machine (timings of the real runs are in `results/`).

## Caveats

The knowledge base was written by the student from official pages (URLs in each file's front-matter) and
summarised; files marked `verify: true` contain facts that have not been checked against the source yet.
Figures such as fees change often and must be re-checked against gov.uk before real use. The files in
`kb/outdated/` are deliberately wrong (superseded guidance) and exist only for the T3 experiment.
CamStart is a coursework prototype and is not a source of immigration or medical advice.
