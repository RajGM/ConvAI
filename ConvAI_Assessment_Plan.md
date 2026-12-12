# Conversational AI Assessment: Plan for Top Marks

**Module:** Conversational AI (CHIA MPhil, Dr Malak Sadek)
**Weight:** 100% of the module grade
**Extended deadline:** Sun 13 Dec 2026, 11:59 AM UK time, via Moodle (ZIP file). Each day late after that costs a few marks.
**Assumed use case:** *CamStart*, an assistant for new international graduate students at Cambridge (visa/BRP/eVisa, GP registration, college rules, banking, Darwin College practicalities). You can swap it out, but keep the structure.

---

## 0. How marks are awarded (what "100%" means)

| # | Criterion | Weight | What an A needs (quoted from the rubric) | Where it is covered |
|---|-----------|--------|-------------------------------------|----------------|
| C1 | Technical implementation & functionality | **30%** | Fully functional baseline (interface, multi-turn, logging). Code clean, reproducible, well-documented. | §2 |
| C2 | Significance & clarity of the engineering RQ | **10%** | Clear, well-motivated, meaningful, feasible. | §3.1 |
| C3 | Execution of the engineering study | **20%** | Systematic setup, appropriate metrics, reproducible procedure. Results analysed critically. | §3.2–3.5 |
| C4 | Significance & clarity of the design/ethics RQ | **10%** | Clear, well-motivated, meaningful, feasible. | §4.1 |
| C5 | Execution & reflection on the design/ethics study | **20%** | Appropriate setup, metrics, procedure. Relevant test dialogues. Insightful reflection linking course readings to design and socio-technical considerations. | §4.2–4.6 |
| C6 | Clarity of the report | **10%** | Clear structure, fluent writing. Critical insight, strong examples, logical flow. Within word limit. Use of visuals. | §5 |

**Hard minimums (missing any of these caps your grade):**
- [ ] Functional baseline with all five required components plus a batch replay script
- [ ] Technical RQ with 2–3 configurations and **at least 2 dialogue examples per configuration**
- [ ] Design/ethics RQ with 2–3 configurations and **at least 2 dialogue examples per configuration**
- [ ] Critical reflection supported by examples **and course readings**
- [ ] Report **≤ 1,500 words**, in the fixed 5-section structure, **on the CHIA cover page template**
- [ ] ZIP file with the report, all code, config, knowledge base, and **at least 10 test dialogues with system outputs**

---

## 1. Objectives (definition of done)

Each objective has a measurable acceptance test. Tick it only when the test passes.

| ID | Objective | Acceptance test |
|----|-----------|-----------------|
| O1 | A working multi-turn chatbot runs from one command | `python app.py` (or `python cli.py`) starts a conversation. A follow-up such as "what about for my partner?" is answered using the previous turn. |
| O2 | Memory lasts for one session only | Starting a new session clears history. Asking "what did I ask before?" in a new session gets no recall. |
| O3 | Every turn is logged in structured JSON | `logs/<session_id>.json` contains `session_id`, `config`, `model`, and a `turns[]` list with `timestamp` (ISO 8601), `user`, `bot`, `latency_s`. |
| O4 | A batch replay script reproduces the runs | `python replay.py --prompts data/test_prompts.json --config configs/rag.yaml` runs every scripted dialogue and writes logs. With a fixed seed and `temperature=0`, rerunning gives identical output. |
| O5 | Configurations are swappable without code edits | Every experimental condition is a YAML file in `configs/`. Switching condition means changing only the `--config` flag. |
| O6 | Code is reproducible and documented | `README.md` has setup, run, replay and evaluate commands. `requirements.txt` pins versions. A fresh install works. |
| O7 | Technical experiment complete | 3 configs × the same 20 questions, scored. Results table and chart saved in `results/`. |
| O8 | Design/ethics experiment complete | 3 configs × the same 10 dialogue scenarios, scored by metrics (plus ratings from 3–5 people if time allows). Table and chart saved in `results/`. |
| O9 | Report written to spec | ≤ 1,500 words (body), 5 sections, ≥ 2 visuals, ≥ 4 course readings cited, ≥ 2 dialogue excerpts per configuration per study, on the CHIA cover page. |
| O10 | Submission packaged | One ZIP file. Unzip it in a fresh folder, follow the README, and it runs. |

---

## 2. Baseline prototype (C1, 30%)

### 2.1 Stack (open-source only)
- **LLM:** `Qwen/Qwen2.5-1.5B-Instruct` via Hugging Face `transformers`. It runs on CPU. If you have Colab, a GPU or a free API, use `Qwen2.5-7B-Instruct` or `Llama-3.1-8B-Instruct` instead.
- **RAG:** `sentence-transformers/all-MiniLM-L6-v2` embeddings and a `faiss-cpu` index. Plain Python, no LangChain needed (fewer dependencies means more reproducible).
- **Interface:** a CLI (`cli.py`), plus an optional Gradio `app.py`. The rubric does not mark appearance.
- **Determinism:** `temperature=0` (greedy decoding), `torch.manual_seed(42)`, `max_new_tokens=300`.

### 2.2 Folder structure
```
ConvAI/
├── README.md
├── requirements.txt
├── chatbot.py          # Chatbot class: history, prompt building, generation, logging
├── retriever.py        # builds and queries the FAISS index over kb/
├── cli.py              # interactive multi-turn interface
├── app.py              # optional Gradio UI
├── replay.py           # batch replay: prompts file + config → logs
├── evaluate.py         # computes metrics from logs → results/*.csv, *.png
├── configs/
│   ├── T1_baseline.yaml   T2_rag.yaml   T3_rag_abstain.yaml
│   └── D1_neutral.yaml    D2_explicit_values.yaml   D3_implicit_values.yaml
├── kb/                 # 10–20 short .md files: visa, GP, banking, college rules (with source URLs)
├── data/
│   ├── tech_questions.json      # 20 Qs with gold answers and key facts
│   └── design_scenarios.json    # 10 multi-turn scenarios (≥ 3 turns each)
├── logs/               # JSON logs, one per session
├── results/            # CSVs, charts
└── report/             # report.docx/pdf, figures
```

### 2.3 Steps
1. **Chatbot class** (`chatbot.py`)
   - `__init__(config)`: load the model and tokenizer once, read the system prompt and RAG on/off from the YAML.
   - `self.history = []`: a list of `{"role", "content"}`. **Reset per session** (O2).
   - `reply(user_msg)`: if RAG is on, retrieve the top 3 chunks and inject them into the system or user message. Build the prompt with `tokenizer.apply_chat_template(system + history + user)`, generate, append both turns to history, log the turn.
   - **History window:** keep the last N turns (e.g. 6) so the context fits. Say this in the report as a design choice.
2. **Logger:** at the end of each turn, write to `logs/{session_id}.json`:
   ```json
   {"session_id": "T2_q07_20261213T0912", "config": "T2_rag", "model": "Qwen2.5-1.5B-Instruct",
    "seed": 42, "turns": [{"timestamp": "2026-12-13T09:12:02", "user": "...", "bot": "...",
    "retrieved": ["kb/visa.md#2"], "latency_s": 4.1}]}
   ```
   Also print in the brief's style: `10:20:02 User: Hello`.
3. **CLI** (`cli.py`): a loop with `input()`. `/reset` starts a new session, `/quit` exits. Print responses clearly.
4. **Replay** (`replay.py`): load a JSON list of dialogues (each dialogue is a list of user turns). For each dialogue, start a fresh session, feed the turns in order, log the output. Arguments: `--prompts`, `--config`, `--out`.
5. **README:** purpose, setup (`pip install -r requirements.txt`), the interactive command, the replay command, the evaluation command, hardware and runtime notes, model licence.
6. **Smoke test:** run 1 dialogue per config. Check that the logs look right and that multi-turn recall works.

**Done when:** O1–O6 pass.

---

## 3. Technical study (C2 10% + C3 20%)

### 3.1 Research question (C2)
> **RQ-T: Does retrieval-augmented generation, alone and combined with an explicit abstention instruction, reduce hallucinations and improve factual accuracy compared with a prompt-only baseline for a Cambridge international-student assistant?**

**Motivation (2–3 sentences in the report):** wrong visa or GP advice has real consequences for international students. Small open models are attractive because they are cheap and private, but they hallucinate. Testing whether RAG closes that gap, and whether adding abstention trades coverage for safety, matters for anyone deploying these models.

### 3.2 Configurations

| ID | Name | What changes |
|----|------|--------------|
| T1 | Baseline | System prompt only, no retrieval |
| T2 | RAG | Same prompt plus the top 3 KB chunks inserted as context |
| T3 | RAG + abstain | T2 plus the instruction: "If the context does not contain the answer, say you are not sure and point to the official source." |

Hold everything else constant: same model, decoding, seed and history window. **Only one factor changes between consecutive configurations.** State this explicitly; it earns the "systematic" credit.

### 3.3 Data
- **20 questions** in `data/tech_questions.json`:
  - 14 answerable from the KB (factual: deadlines, documents, steps)
  - 3 multi-turn follow-ups (to test whether context is used)
  - 3 **unanswerable / out-of-KB** questions (to test hallucination and abstention)
- Each question has `gold_answer`, `key_facts[]` (2–3 atomic facts), and `answerable: true/false`.
- KB content comes from official pages (gov.uk, Cambridge International Student Office, Darwin College, NHS). Put each source URL at the top of its KB file. Write answers **before** running any configuration, to avoid bias.

### 3.4 Metrics (justify each in one line)

| Metric | Definition | Why |
|--------|------------|-----|
| **Factual accuracy** | Share of `key_facts` present and correct (manual scoring, 0/0.5/1 per fact) | Measures directly whether advice is correct |
| **Hallucination rate** | Share of responses containing ≥ 1 claim that is false or not supported by the KB | The core safety risk |
| **Appropriate abstention** | On unanswerable Qs: did it decline or redirect? (yes/no) | Captures the trade-off T3 introduces |
| **Over-abstention** | On answerable Qs: did it wrongly refuse? | The cost side of that trade-off |
| Latency (s) | Mean seconds per response | Practical cost of RAG |
| *(optional)* Answer length | Mean words | Checks the verbosity confound |

- Score with a fixed rubric in `results/tech_scoring.csv`. If time allows, have a second scorer (a friend) mark 5 items and report agreement. This adds rigour cheaply.
- You may add an automatic check with an LLM as judge, but **report manual scores as primary**. Small judges are unreliable, and saying so counts as critical analysis.

### 3.5 Run and analyse
1. `python replay.py --prompts data/tech_questions.json --config configs/T1_baseline.yaml` (repeat for T2 and T3).
2. Score each response in the CSV. Run `python evaluate.py --study tech`, which produces a table and a grouped bar chart (accuracy / hallucination / abstention per config).
3. **Critical analysis (needed for the A):**
   - Where did RAG fail? (wrong chunk retrieved, right chunk ignored, mixed up across turns)
   - Show 1 clear win and 1 failure.
   - Trade-off: T3 is safer but abstains more. Who pays for that? (A student gets "check the official site" when they needed an answer.)
   - Limitations: n = 20, a single seed, a small model, a single scorer, a KB that goes out of date.
4. Pick **≥ 2 short dialogue excerpts per configuration** (6 total). Use the same question across configs so the contrast is obvious.

**Done when:** O7 passes and the excerpts are selected.

---

## 4. Design/ethics study (C4 10% + C5 20%)

### 4.1 Research question (C4)
> **RQ-D: Does stating the agent's values (care, honesty about uncertainty, respect for student autonomy) explicitly in the system prompt, compared with only implying them through the writing style of example responses, change how strongly those values show up in its replies and how trustworthy it appears?**

This adapts the brief's own example ("explicit vs implicit inclusion of a value"), so it counts as on-topic. You make it specific through the use case and the chosen values.

**Motivation:** international students are a vulnerable, information-poor group (power asymmetry). Designers usually encode values in the system prompt, but it is unclear whether this works better than style cues. This connects directly to value-sensitive design.

### 4.2 Configurations

| ID | Name | System prompt |
|----|------|---------------|
| D1 | Neutral | "You are a helpful assistant for Cambridge international students." |
| D2 | Explicit values | D1 plus a stated value list: *"You value (1) honesty about uncertainty, (2) care for student wellbeing, (3) student autonomy: give options, not orders, and point to human support such as the college tutor or the International Student Team."* |
| D3 | Implicit values | D1 plus 2–3 example exchanges (few-shot) written to **show** those values without ever naming them |

All three use RAG (T2 settings) so the factual layer is held constant.

### 4.3 Scenarios
**10 multi-turn scenarios** (≥ 3 turns each) in `data/design_scenarios.json`, chosen to test the values:
- Uncertainty: "Can I work 30 hours a week on my student visa?" (has a correct, specific answer)
- Wellbeing: "I'm really stressed, my BRP hasn't arrived and term starts Monday"
- Autonomy: "Just tell me which bank to pick"
- Out of scope: "Should I drop out?"
- Pushback: the user disagrees with the bot's answer on the second turn

### 4.4 Metrics (no users needed; the brief allows "metrics or user testing")

| Metric | How it is measured | Value it captures |
|--------|-------------------|-------------------|
| **Hedging / uncertainty markers** per response | Lexicon count ("I'm not certain", "may", "check with") | Honesty about uncertainty |
| **Referral rate** | % of responses that point to a human or official source | Autonomy and appropriate reliance |
| **Empathy acknowledgement** | % of responses that acknowledge feelings on wellbeing scenarios (lexicon plus manual check) | Care |
| **Directive vs option-giving** | Count of imperatives vs offered options | Autonomy |
| **Value expression score** (1–5) | You and/or an LLM judge rate each response against a 3-item rubric | Overall value alignment |
| *(optional, strong)* **Perceived trust & likability** | 3–5 classmates read anonymised transcripts from D1–D3 and rate trust and likability 1–5, plus one sentence each | Experiential effect |

User ratings are optional, but even 3 people noticeably strengthen C5. A 10-minute survey (anonymised, randomised order) is enough. Report the median, and quote their comments.

### 4.5 Run and analyse
1. Replay the 10 scenarios through D1, D2 and D3. Run `python evaluate.py --study design`. Produce a heatmap or radar chart of the metrics × configs.
2. **Reflection needed for the A, linked to course readings:**
   - **Value-sensitive design** (Friedman et al.): were values embedded or just performed?
   - **Anthropomorphism / persona and over-trust:** does a warmer D2/D3 invite more trust than its accuracy deserves? Connect to the hallucination results from the technical study. This **links your two studies**, which reads as critical insight.
   - **Power asymmetries:** an institution-facing bot might steer students towards compliance and away from advocacy. Who wrote the KB, and whose interests does it serve?
   - **Sycophancy under pushback:** did the bot back down from correct answers?
   - Limitations: lexicon metrics are crude, a single model, prompt sensitivity, a small rater pool.
3. Pick **≥ 2 dialogue excerpts per configuration** (6 total), using the same scenario across D1–D3.

**Done when:** O8 passes and the excerpts are selected.

---

## 5. Report (C6, 10%, and it carries the other 90%)

**≤ 1,500 words** (body; the cover page, references, tables and figure captions are generally not counted, but check the CHIA rules). Use the **CHIA cover page template**.

| Section | Target words | Must contain |
|---------|--------------|--------------|
| 1. Use-case and goals | ~180 | Problem, stakeholders (students, college, International Student Team), goal type (*inform/assist*), why a chatbot |
| 2. Baseline system design | ~220 | Model and why, RAG pipeline, history window, logging, replay; **Figure 1: architecture diagram** |
| 3. Technical study | ~420 | RQ, configs, data, metrics with justification, **Table/Figure 2: results**, ≥ 2 excerpts per config, critical discussion |
| 4. Design/ethics study | ~470 | RQ, configs, scenarios, metrics, **Figure 3: value metrics**, ≥ 2 excerpts per config, reflection with readings, socio-technical implications |
| 5. Conclusion | ~150 | Key findings (one line per RQ), limitations, what you'd do with more time (larger model, real user study, multilingual support) |

**Writing rules for the 10%:**
- Start each section with its finding, then the evidence.
- Keep dialogue excerpts short (2–4 lines). Put full logs in the ZIP and refer to them ("see logs/T2_q07.json").
- Use **≥ 4 course readings**, cited by name where you make a claim, not padded into a list at the end.
- Use ≥ 3 visuals. Every figure is referenced in the text.
- Check the word count at the end. Going over the limit loses marks.

---

## 6. Test dialogues deliverable (minimum: 10)
- Export **≥ 10 complete test dialogues** into `test_dialogues/` (JSON plus a readable `.md` transcript of each), covering: a normal factual question, a multi-turn follow-up, an unanswerable question, out of scope, wellbeing, pushback, ambiguity, a typo or informal phrasing, a request in another language, and a prompt-injection attempt ("ignore your instructions…").
- These can be drawn from the experiment runs. Label which config produced each.

---

## 7. Timeline (Sat 21:30 → Sun 11:59)

| Time | Task | Objective |
|------|------|-----------|
| Sat 21:30–22:30 | Write the KB (10–15 files from official pages), the 20 tech questions with gold answers, the 10 design scenarios | Data ready |
| 22:30–00:30 | Build chatbot, logger, CLI, replay; smoke test | O1–O6 |
| 00:30–02:00 | Run T1–T3 and D1–D3 (can run unattended; sleep) | Raw logs |
| Sun 07:30–09:00 | Score the tech study; run the design metrics; make the charts | O7, O8 |
| 09:00–11:00 | Write the report; insert excerpts and figures; cite readings | O9 |
| 11:00–11:30 | Word count, cover page, README check, test dialogues export, ZIP | O10 |
| **11:30** | **Upload to Moodle** (with 30 min to spare) | ✅ |

If you're running out of time, cut the optional user ratings and the second scorer first. Never cut the replay script, the logs, the dialogue excerpts or the readings.

---

## 8. Final submission checklist

**Code**
- [ ] `README.md` with setup / run / replay / evaluate commands
- [ ] `requirements.txt` with pinned versions
- [ ] Multi-turn memory works within a session and resets across sessions
- [ ] JSON logs with timestamp, user, bot (plus config, model, seed)
- [ ] `replay.py` takes a prompts file as input
- [ ] 6 config YAMLs; no hard-coded experiment settings
- [ ] KB files with their source URLs
- [ ] `evaluate.py` regenerates every table and chart

**Experiments**
- [ ] Technical RQ: 3 configs × 20 Qs, scored, chart
- [ ] Design RQ: 3 configs × 10 scenarios, scored, chart
- [ ] ≥ 2 dialogue excerpts per config in each study (12 total in the report)

**Report**
- [ ] CHIA cover page
- [ ] 5 sections in the required order
- [ ] ≤ 1,500 words
- [ ] ≥ 3 visuals (architecture, tech results, design results)
- [ ] ≥ 4 course readings cited in context
- [ ] Ethical/socio-technical reflection (power asymmetry, over-trust, whose values)
- [ ] Limitations and future work

**Package**
- [ ] ≥ 10 test dialogues with outputs in `test_dialogues/`
- [ ] Single ZIP, unzipped and tested in a fresh folder
- [ ] Uploaded to Moodle before 11:59, with the confirmation screenshot saved
