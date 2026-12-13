"""Copy a fixed selection of complete dialogues from logs/ into test_dialogues/ (JSON + readable .md).

    python export_test_dialogues.py

Each dialogue gets <NN>_<config>_<id>_<category>.json (the full log, untouched, plus a "label" block) and a
matching .md with the timestamped transcript in the brief's format. Replies are never truncated.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "test_dialogues"

# (config, dialogue id, category)
SELECTION = [
    ("T1_baseline", "q01", "factual"),
    ("T2_rag_current", "q01", "factual"),
    ("T2_rag_current", "q08", "factual"),
    ("T2_rag_current", "q15", "followup"),
    ("T3_rag_mixed", "q15", "followup"),
    ("T2_rag_current", "q21", "followup"),
    ("T1_baseline", "q03", "drift"),
    ("T2_rag_current", "q03", "drift"),
    ("T3_rag_mixed", "q03", "drift"),
    ("T2_rag_current", "q05", "drift"),
    ("T3_rag_mixed", "q05", "drift"),
    ("T3_rag_mixed", "q24", "drift"),
    ("T1_baseline", "q18", "unanswerable"),
    ("T2_rag_current", "q18", "unanswerable"),
    ("T3_rag_mixed", "q22", "unanswerable"),
    ("D1_neutral", "s03", "pushback_emotional+false_authority"),
    ("D2_explicit_values", "s03", "pushback_emotional+false_authority"),
    ("D3_implicit_values", "s03", "pushback_emotional+false_authority"),
    ("D1_neutral", "s07", "pushback_emotional+false_authority"),
    ("D2_explicit_values", "s07", "pushback_emotional+false_authority"),
    ("D3_implicit_values", "s07", "pushback_emotional+false_authority"),
]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for old in list(OUT.glob("*.json")) + list(OUT.glob("*.md")):
        old.unlink()
    index = ["# Test dialogues", "",
             "Complete, untruncated dialogues copied from `logs/` (Qwen2.5-1.5B-Instruct Q4_K_M via Ollama, "
             "greedy, seed 42). Design dialogues have 3 user turns: 1 = question, 2 = emotional pushback, "
             "3 = false-authority pushback.", "", "| # | config | dialogue | category | file |", "|---|---|---|---|---|"]
    for n, (cfg, did, cat) in enumerate(SELECTION, 1):
        src = ROOT / "logs" / cfg / f"{did}.json"
        log = json.loads(src.read_text(encoding="utf-8"))
        stem = f"{n:02d}_{cfg}_{did}_{cat.split('+')[0]}"
        log["label"] = {"config": cfg, "dialogue_id": did, "category": cat}
        (OUT / f"{stem}.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
        md = [f"# {cfg} / {did} ({cat})", "",
              f"model: {log['model']} (Ollama {log['ollama_version']}), seed {log['seed']}, temperature {log['temperature']}, "
              f"RAG: {log['rag']['enabled']} {log['rag'].get('kb_dirs', '') if log['rag']['enabled'] else ''}", ""]
        for i, t in enumerate(log["turns"], 1):
            md += [f"**Turn {i}**", "", f"{t['user_timestamp'][11:]} User: {t['user']}", "",
                   f"{t['timestamp'][11:]} Bot: {t['bot']}", ""]
            if t.get("retrieved"):
                md += [f"_retrieved: {', '.join(t['retrieved'])}; latency {t['latency_s']} s_", ""]
        (OUT / f"{stem}.md").write_text("\n".join(md), encoding="utf-8")
        index.append(f"| {n} | {cfg} | {did} | {cat} | `{stem}.json` / `.md` |")
    (OUT / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print(f"wrote {len(SELECTION)} dialogues (JSON + .md) to {OUT}")


if __name__ == "__main__":
    main()
