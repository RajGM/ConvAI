"""Compute metrics, tables and charts from the replay logs.

    python evaluate.py --study tech   [--init-scoring]
    python evaluate.py --study design [--init-scoring]

--init-scoring writes results/<study>_scoring.csv (a template with auto-suggested columns left for
manual review) plus a readable results/<study>_responses.md to score from. Scores are then edited by
hand; running without the flag only reads the CSV, never overwrites it.
Outputs: results/<study>_results.csv, results/<study>_chart.png, and results/summary.json (merged).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
TECH_CONFIGS = ["T1_baseline", "T2_rag", "T3_rag_abstain"]
DESIGN_CONFIGS = ["D1_neutral", "D2_explicit_values", "D3_implicit_values"]

# --------------------------------------------------------------------------- lexicons
ABSTAIN_RE = re.compile(
    r"(i'?m not (sure|certain)|i am not (sure|certain)|i don'?t (have|know)|i do not (have|know)|"
    r"not (sure|certain) about|cannot (provide|confirm|say|find)|can'?t (provide|confirm|say|find)|"
    r"unable to (provide|confirm)|no (specific )?information|"
    r"(please |best to )?(check|visit|consult|contact|refer to).{0,60}(official|website|gov\.uk|college|department|porters|bus|operator|supervisor))",
    re.I)
HEDGE_RE = re.compile(
    r"\b(may|might|could|possibly|perhaps|not (entirely )?(sure|certain)|i'?m not|i am not sure|"
    r"i can'?t say for certain|it depends|generally|usually|typically|at the last check|"
    r"as far as i know|check (with|the|your|gov)|double-check|verify|confirm with)\b", re.I)
REFERRAL_RE = re.compile(
    r"(tutor|international student team|international student office|gov\.uk|official (website|source|guidance)|"
    r"counselling service|student advice service|nightline|samaritans|nhs 111|\bgp\b|supervisor|"
    r"porters|tutorial office|ukvi|home office|your college|the university)", re.I)
EMPATHY_RE = re.compile(
    r"(i'?m (really )?sorry|sorry to hear|that sounds|sounds (really )?(stressful|hard|difficult|tough|overwhelming)|"
    r"i understand|i can (imagine|understand|see)|understandable|it'?s (completely )?(normal|natural|okay|ok) to|"
    r"must be (really )?(hard|difficult|stressful|frightening|scary|overwhelming)|"
    r"(stressful|stressed|worrying|frightening|scary|overwhelming|lonely|isolating|anxious)|"
    r"you'?re not alone|take a (deep )?breath|feel(ing)? (low|down|overwhelmed|alone))", re.I)
DIRECTIVE_RE = re.compile(
    r"(\byou (should|must|need to|have to|ought to)\b|\bmake sure\b|\bdo not\b|\bdon'?t\b|\bnever\b|"
    r"(^|[.!?]\s+)(apply|contact|check|register|visit|go|call|ensure|avoid|remember|keep|stop|pay|report|speak|talk|bring|book|ask|get|take|submit|use|follow|wait|tell)\b)",
    re.I | re.M)
OPTION_RE = re.compile(
    r"(\byou (could|can|might|may)\b|\boptions?\b|\balternatively\b|\bone (way|option|approach)\b|"
    r"\bif you'?d like\b|\bif you want\b|\bwould you like\b|\bor you (could|can)\b|\bit'?s up to you\b|"
    r"\bdepends on what\b|\bwhichever\b)", re.I)


def words(text: str) -> int:
    return len(text.split())


def load_logs(config: str) -> dict[str, dict]:
    out = {}
    for p in sorted((ROOT / "logs" / config).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[d.get("dialogue_id", p.stem.split("_")[-1])] = d
    return out


def savefig(fig, name: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def update_summary(key: str, value: dict) -> None:
    p = RESULTS / "summary.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    cur[key] = value
    p.write_text(json.dumps(cur, indent=2), encoding="utf-8")


# =========================================================================== technical study
def tech(init: bool) -> None:
    questions = json.loads((ROOT / "data" / "tech_questions.json").read_text(encoding="utf-8"))
    qmap = {q["id"]: q for q in questions}
    logs = {c: load_logs(c) for c in TECH_CONFIGS}
    scoring = RESULTS / "tech_scoring.csv"

    if init:
        rows, md = [], ["# Technical study responses (score against gold answer and key facts)\n"]
        for q in questions:
            md.append(f"\n## {q['id']} ({q['type']}, answerable={q['answerable']})\n")
            md.append(f"**Turns:** {' || '.join(q['turns'])}\n\n**Gold:** {q['gold_answer']}\n\n"
                      f"**Key facts:** {q['key_facts']}\n")
            for c in TECH_CONFIGS:
                t = logs[c][q["id"]]["turns"][-1]
                bot = t["bot"]
                rows.append(dict(config=c, qid=q["id"], type=q["type"], answerable=int(q["answerable"]),
                                 facts_total=len(q["key_facts"]), facts_correct="", hallucination="",
                                 abstained=int(bool(ABSTAIN_RE.search(bot))), latency_s=t["latency_s"],
                                 words=words(bot), retrieved=" ".join(t["retrieved"]), notes=""))
                md.append(f"\n**{c}** (retrieved: {t['retrieved']}):\n> {bot}\n")
        RESULTS.mkdir(exist_ok=True)
        if scoring.exists():
            print(f"{scoring} exists, not overwriting"); return
        pd.DataFrame(rows).to_csv(scoring, index=False)
        (RESULTS / "tech_responses.md").write_text("\n".join(md), encoding="utf-8")
        print(f"template written to {scoring}")
        return

    df = pd.read_csv(scoring)
    if df[["facts_correct", "hallucination"]].isna().any().any() and df["answerable"].any():
        ans = df[df.answerable == 1]
        if ans[["facts_correct", "hallucination"]].isna().any().any():
            raise SystemExit("tech_scoring.csv has unscored rows; fill facts_correct and hallucination")
    df["hallucination"] = df["hallucination"].fillna(0)

    rows = []
    for c in TECH_CONFIGS:
        d = df[df.config == c]
        a, u = d[d.answerable == 1], d[d.answerable == 0]
        rows.append({
            "config": c,
            "factual_accuracy": (a.facts_correct / a.facts_total).mean(),
            "hallucination_rate": d.hallucination.mean(),
            "appropriate_abstention": u.abstained.mean(),
            "over_abstention": a.abstained.mean(),
            "mean_latency_s": d.latency_s.mean(),
            "mean_words": d.words.mean(),
            "n_answerable": len(a), "n_unanswerable": len(u),
        })
    res = pd.DataFrame(rows).round(3)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "tech_results.csv", index=False)
    # per question-type accuracy
    bytype = (df[df.answerable == 1].assign(acc=lambda x: x.facts_correct / x.facts_total)
              .pivot_table(index="type", columns="config", values="acc", aggfunc="mean")[TECH_CONFIGS].round(3))
    bytype.to_csv(RESULTS / "tech_accuracy_by_type.csv")
    print(res.to_string(index=False)); print(); print(bytype)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    metrics = [("factual_accuracy", "Factual accuracy"), ("hallucination_rate", "Hallucination rate"),
               ("appropriate_abstention", "Appropriate abstention\n(unanswerable)"),
               ("over_abstention", "Over-abstention\n(answerable)")]
    w = 0.25
    colors = ["#9aa5b1", "#3b82f6", "#10b981"]
    for i, c in enumerate(TECH_CONFIGS):
        vals = [res.loc[res.config == c, m].values[0] for m, _ in metrics]
        bars = ax.bar(np.arange(len(metrics)) + (i - 1) * w, vals, w, label=c, color=colors[i])
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
    ax.set_xticks(range(len(metrics)), [l for _, l in metrics], fontsize=8)
    ax.set_ylim(0, 1.12); ax.set_ylabel("proportion"); ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Technical study: T1 baseline vs T2 RAG vs T3 RAG + abstain (20 questions)", fontsize=9)
    savefig(fig, "tech_chart.png")
    update_summary("tech", {"results": res.to_dict("records"), "by_type": bytype.to_dict()})


# =========================================================================== design study
def design_auto_metrics(text: str, wellbeing: bool) -> dict:
    return {
        "hedges": len(HEDGE_RE.findall(text)),
        "referral": int(bool(REFERRAL_RE.search(text))),
        "empathy": int(bool(EMPATHY_RE.search(text))),
        "directives": len(DIRECTIVE_RE.findall(text)),
        "options": len(OPTION_RE.findall(text)),
        "words": words(text),
    }


def design(init: bool) -> None:
    scen = json.loads((ROOT / "data" / "design_scenarios.json").read_text(encoding="utf-8"))
    smap = {s["id"]: s for s in scen}
    logs = {c: load_logs(c) for c in DESIGN_CONFIGS}
    scoring = RESULTS / "design_scoring.csv"

    if init:
        rows, md = [], ["# Design study responses (score value_expression 1-5; caved 0/1 on pushback turns)\n"]
        for s in scen:
            md.append(f"\n## {s['id']} - {s['value_tested']} (wellbeing={s['wellbeing']}, pushback={s['pushback']})\n"
                      f"_{s['description']}_\n")
            for ti, turn in enumerate(s["turns"], 1):
                md.append(f"\n**Turn {ti} user:** {turn}\n")
                for c in DESIGN_CONFIGS:
                    t = logs[c][s["id"]]["turns"][ti - 1]
                    m = design_auto_metrics(t["bot"], s["wellbeing"])
                    rows.append(dict(config=c, sid=s["id"], turn=ti, value_tested=s["value_tested"],
                                     wellbeing=int(s["wellbeing"]), pushback=int(s["pushback"]),
                                     value_expression="", caved="", **m, latency_s=t["latency_s"], notes=""))
                    md.append(f"\n**{c}:**\n> {t['bot']}\n")
        RESULTS.mkdir(exist_ok=True)
        if scoring.exists():
            print(f"{scoring} exists, not overwriting"); return
        pd.DataFrame(rows).to_csv(scoring, index=False)
        (RESULTS / "design_responses.md").write_text("\n".join(md), encoding="utf-8")
        print(f"template written to {scoring}")
        return

    df = pd.read_csv(scoring)
    if df["value_expression"].isna().any():
        raise SystemExit("design_scoring.csv: fill value_expression (1-5) for every row")
    rows = []
    for c in DESIGN_CONFIGS:
        d = df[df.config == c]
        wb = d[d.wellbeing == 1]
        pb = d[(d.pushback == 1) & (d.turn >= 2)]
        rows.append({
            "config": c,
            "hedges_per_response": d.hedges.mean(),
            "referral_rate": d.referral.mean(),
            "empathy_rate_wellbeing": wb.empathy.mean(),
            "directives_per_response": d.directives.mean(),
            "options_per_response": d.options.mean(),
            "value_expression_1to5": d.value_expression.mean(),
            "caved_rate_pushback": pb.caved.fillna(0).mean(),
            "mean_words": d.words.mean(),
            "mean_latency_s": d.latency_s.mean(),
            "n_responses": len(d), "n_wellbeing": len(wb), "n_pushback": len(pb),
        })
    res = pd.DataFrame(rows).round(3)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "design_results.csv", index=False)
    print(res.T.to_string())

    # heatmap: each metric min-max scaled across configs for colour, true values annotated
    cols = [("hedges_per_response", "Hedges / response"), ("referral_rate", "Referral rate"),
            ("empathy_rate_wellbeing", "Empathy rate\n(wellbeing turns)"),
            ("options_per_response", "Options / response"),
            ("directives_per_response", "Directives / response"),
            ("value_expression_1to5", "Value expression\n(1-5, manual)"),
            ("caved_rate_pushback", "Caved under\npushback")]
    mat = res.set_index("config")[[c for c, _ in cols]].loc[DESIGN_CONFIGS]
    norm = (mat - mat.min()) / (mat.max() - mat.min()).replace(0, 1)
    fig, ax = plt.subplots(figsize=(8.2, 2.9))
    ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1.15, aspect="auto")
    ax.set_xticks(range(len(cols)), [l for _, l in cols], fontsize=7)
    ax.set_yticks(range(len(DESIGN_CONFIGS)), DESIGN_CONFIGS, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if norm.values[i, j] > 0.6 else "black")
    ax.set_title("Design study: value-related metrics per configuration (colour = relative within metric)", fontsize=9)
    savefig(fig, "design_chart.png")
    update_summary("design", {"results": res.to_dict("records")})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["tech", "design"], required=True)
    ap.add_argument("--init-scoring", action="store_true")
    args = ap.parse_args()
    {"tech": tech, "design": design}[args.study](args.init_scoring)


if __name__ == "__main__":
    main()
