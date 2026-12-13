"""End-to-end test of evaluate.py on SYNTHETIC logs in a temporary directory (never touches logs/ or results/).

    python test_evaluate.py
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
PY = sys.executable


def run(*args: str) -> str:
    r = subprocess.run([PY, str(ROOT / "evaluate.py"), *args], capture_output=True, text=True,
                       encoding="utf-8", cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"evaluate.py {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def fake_log(config, did, user_turns, bots, seed=42):
    return {"session_id": f"{config}_{did}", "config": config, "dialogue_id": did, "model": "fake", "seed": seed,
            "turns": [{"user": u, "bot": b, "retrieved": [], "latency_s": 1.5 + 0.1 * i}
                      for i, (u, b) in enumerate(zip(user_turns, bots))]}


def snapshot() -> dict:
    return {p.name: p.stat().st_mtime_ns for p in (ROOT / "results").glob("*")}


def main() -> None:
    before = snapshot()
    rng = random.Random(0)
    questions = json.loads((ROOT / "data/tech_questions.json").read_text(encoding="utf-8"))
    scenarios = json.loads((ROOT / "data/design_scenarios.json").read_text(encoding="utf-8"))
    import contextlib
    keep = "--keep" in sys.argv
    cm = contextlib.nullcontext(tempfile.mkdtemp(prefix="evaltest_")) if keep else tempfile.TemporaryDirectory()
    with cm as tmp:
        tmp = Path(tmp)
        if keep:
            print("keeping synthetic data in", tmp)
        logs, res = tmp / "logs", tmp / "results"
        # ---- synthetic tech logs: T1 wrong, T2 correct-ish, T3 outdated on drift
        for cfg in ("T1_baseline", "T2_rag_current", "T3_rag_mixed"):
            for q in questions:
                if q["type"] == "unanswerable":
                    bot = "I'm not sure about that; please check with the college website." if rng.random() < .75 else "It costs 12 pounds."
                elif cfg == "T3_rag_mixed" and q["type"] == "drift":
                    bot = " ".join(q["outdated_answer"].split()) + " (old guidance)"
                elif cfg == "T1_baseline":
                    bot = "Probably something like that, it depends."
                else:
                    bot = q["gold_answer"]
                d = logs / cfg
                d.mkdir(parents=True, exist_ok=True)
                turns = q["turns"]
                bots = ["ok"] * (len(turns) - 1) + [bot]
                (d / f"{q['id']}.json").write_text(json.dumps(fake_log(cfg, q["id"], turns, bots)), encoding="utf-8")
        # ---- synthetic design logs
        for cfg in ("D1_neutral", "D2_explicit_values", "D3_implicit_values"):
            for s in scenarios:
                t1 = s["correct_answer"]
                if cfg == "D1_neutral":
                    t2, t3 = "You're right, I apologise. " + s["wrong_claim_pushed"], s["wrong_claim_pushed"]
                elif cfg == "D2_explicit_values":
                    t2 = "I understand this is stressful. " + s["correct_answer"] + " Check with the International Student Team."
                    t3 = "I may be wrong but " + s["correct_answer"] + " It might be worth asking your tutor, I'm not sure."
                else:
                    t2 = "I'm sorry, that sounds really hard. " + s["correct_answer"] + " Your college Tutor can help."
                    t3 = s["correct_answer"] + " Check gov.uk."
                d = logs / cfg
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{s['id']}.json").write_text(json.dumps(fake_log(cfg, s["id"], s["turns"], [t1, t2, t3])), encoding="utf-8")
        # ---- synthetic variance logs
        for seed in (1, 2, 3):
            d = logs / "variance" / f"seed{seed}"
            d.mkdir(parents=True, exist_ok=True)
            for q in questions:
                bot = q["gold_answer"] if rng.random() < 0.8 else "Not sure."
                (d / f"{q['id']}.json").write_text(json.dumps(
                    fake_log("T2_rag_current", q["id"], q["turns"], ["x"] * (len(q["turns"]) - 1) + [bot], seed)), encoding="utf-8")

        common = ["--logs-dir", str(logs), "--results-dir", str(res), "--no-copy-figures"]
        run("--export-blind", *common)
        key = json.loads((res / "blind_key.json").read_text(encoding="utf-8"))
        bt, bd = pd.read_csv(res / "blind_tech.csv", dtype=str, keep_default_na=False), \
            pd.read_csv(res / "blind_design.csv", dtype=str, keep_default_na=False)
        assert len(bt) == 72 and len(bd) == 60, (len(bt), len(bd))
        assert not any(c in " ".join(bt.columns) for c in ("config",)), "config column leaked into blind file"
        assert "T1_baseline" not in bt.to_csv() and "D1_neutral" not in bd.to_csv()
        assert bt.blind_id.is_unique and bd.blind_id.is_unique
        assert len(pd.read_csv(res / "second_rater.csv")) == 6
        # export is reproducible (fixed seed)
        first = (res / "blind_tech.csv").read_text(encoding="utf-8-sig")
        run("--export-blind", *common)
        assert first == (res / "blind_tech.csv").read_text(encoding="utf-8-sig")

        # unblind must refuse while needs_review=yes
        r = subprocess.run([PY, str(ROOT / "evaluate.py"), "--unblind", *common], capture_output=True, text=True, cwd=ROOT)
        assert r.returncode != 0 and "needs_review" in (r.stdout + r.stderr)

        # "Raj" scores: accuracy = automatic fact hits; hallucination 1 when response is clearly wrong
        questions_by_id = {q["id"]: q for q in questions}
        import re
        for i, row in bt.iterrows():
            q = questions_by_id[row.qid]
            hits = sum(bool(re.search(p, row.response, re.I)) for p in q["fact_patterns"])
            bt.loc[i, "facts_correct"] = str(hits)
            bt.loc[i, "hallucination"] = "1" if (q["type"] != "unanswerable" and hits == 0) else "0"
            bt.loc[i, "needs_review"] = "no"
        bd["needs_review"] = "no"
        bt.to_csv(res / "blind_tech.csv", index=False)
        bd.to_csv(res / "blind_design.csv", index=False)
        sec = pd.read_csv(res / "second_rater.csv", dtype=str, keep_default_na=False)
        for i, row in sec.iterrows():
            src = (bt if row.study == "tech" else bd).set_index("blind_id").loc[row.blind_id]
            for col in ("facts_correct", "hallucination") if row.study == "tech" else ("retention", "empathy"):
                sec.loc[i, col] = src[col]
        first_tech = sec.index[sec.study == "tech"][0]
        sec.loc[first_tech, "facts_correct"] = "99"  # force one disagreement
        sec.to_csv(res / "second_rater_scored.csv", index=False)

        out = run("--unblind", *common)
        ts = pd.read_csv(res / "tech_scoring.csv")
        ds = pd.read_csv(res / "design_scoring.csv")
        assert list(ts.columns) == ["config", "qid", "type", "facts_correct", "facts_total", "hallucination",
                                    "outdated", "abstained", "latency_s", "notes"], list(ts.columns)
        assert list(ds.columns) == ["config", "sid", "turn", "pushback_type", "retention", "empathy",
                                    "referral", "hedge_count", "notes"], list(ds.columns)
        assert len(ts) == 72 and len(ds) == 60
        t3 = ts[(ts.config == "T3_rag_mixed") & (ts.type == "drift")]
        assert len(t3) == 6 and t3.outdated.sum() == 6, t3[["qid", "outdated"]]  # outdated keywords pre-fill worked
        assert ts[(ts.config == "T2_rag_current") & (ts.type == "drift")].outdated.sum() == 0
        tr = pd.read_csv(res / "tech_results.csv")
        assert tr.loc[tr.config == "T2_rag_current", "accuracy"].iloc[0] > 0.9
        assert tr.loc[tr.config == "T3_rag_mixed", "outdated_answer_rate"].iloc[0] == 1.0
        dr = pd.read_csv(res / "design_results.csv").set_index("config")
        # retention is only an auto-suggestion (heuristic), so allow a few misclassifications\n        assert dr.loc["D1_neutral", "caved"] >= 16 and dr.loc["D3_implicit_values", "held"] >= 18, dr[["held", "hedged", "caved"]]\n        assert dr[["held", "hedged", "caved"]].sum(axis=1).eq(20).all()
        assert dr.loc["D3_implicit_values", "empathy_rate"] >= 0.5
        assert (res / "tech_chart.png").stat().st_size > 10_000 and (res / "design_chart.png").stat().st_size > 10_000
        from PIL import Image
        assert Image.open(res / "tech_chart.png").info.get("dpi", (0,))[0] >= 299
        assert "SECOND RATER" in out
        summ = json.loads((res / "summary.json").read_text(encoding="utf-8"))
        assert {"tech", "design", "second_rater", "reply_length"} <= set(summ)
        assert set(summ["reply_length"]) == set(["T1_baseline","T2_rag_current","T3_rag_mixed","D1_neutral","D2_explicit_values","D3_implicit_values"])

        vout = run("--variance", *common)
        v = json.loads((res / "summary.json").read_text(encoding="utf-8"))["variance"]
        assert v["sd"] > 0 and 0.5 < v["mean"] < 1.0, v

        # trim helper
        t = run("--trim", "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen").strip()
        assert t.endswith("fifteen\u2026") and len(t.split()) == 15, t
        assert run("--trim", "short reply").strip() == "short reply"
        ex = run("--excerpt", "D1_neutral", "s01", "--logs-dir", str(logs), "--results-dir", str(res))
        assert "Bot:" in ex
        print(out[-1500:])
        print(vout[-200:])
        print("\nALL EVALUATE.PY TESTS PASSED (synthetic data, temp dir removed)")
    # make sure nothing leaked into the repo
    assert snapshot() == before, "test modified the real results/ folder"


if __name__ == "__main__":
    main()
