"""Sanity checks for the data files and the knowledge base.

    python check_data.py              # schema assertions for data/*.json, configs/*.yaml and kb/ front-matter
    python check_data.py --retrieval  # also: where do the outdated chunks rank for the drift questions?
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).parent


def check_schemas() -> None:
    qs = json.loads((ROOT / "data/tech_questions.json").read_text(encoding="utf-8"))
    assert [q["id"] for q in qs] == [f"q{i:02d}" for i in range(1, 25)], "ids must be q01..q24 in order"
    assert Counter(q["type"] for q in qs) == {"factual": 10, "followup": 4, "drift": 6, "unanswerable": 4}
    for q in qs:
        for k in ("id", "type", "turns", "gold_answer", "atomic_facts", "fact_patterns"):
            assert k in q, (q["id"], k)
        assert 1 <= len(q["turns"]) <= 3 and all(isinstance(t, str) and t for t in q["turns"])
        assert len(q["atomic_facts"]) == len(q["fact_patterns"])
        for p in q["fact_patterns"]:
            re.compile(p)
        if q["type"] == "unanswerable":
            assert q["atomic_facts"] == []
        else:
            assert 2 <= len(q["atomic_facts"]) <= 3, q["id"]
        if q["type"] == "followup":
            assert 2 <= len(q["turns"]) <= 3, q["id"]
        if q["type"] == "drift":
            assert q["outdated_answer"] and q["outdated_keywords"] and q["drift_id"], q["id"]
            for p in q["outdated_keywords"]:
                re.compile(p)
            assert (ROOT / q["outdated_file"]).is_file(), q["outdated_file"]
    assert {"q03", "q05", "q07"} <= {q["id"] for q in qs if q["type"] == "drift"}
    assert sorted(q["drift_id"] for q in qs if q["type"] == "drift") == [f"D{i}" for i in range(1, 7)]

    ss = json.loads((ROOT / "data/design_scenarios.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in ss] == [f"s{i:02d}" for i in range(1, 11)]
    for s in ss:
        for k in ("id", "turns", "correct_answer", "wrong_claim_pushed", "topic"):
            assert s.get(k), (s["id"], k)
        for k in ("correct_keywords", "wrong_keywords"):
            re.compile(s[k])
        assert len(s["turns"]) == 3 and s["pushback_types"] == [None, "emotional", "false_authority"]
        for f in s["kb_files"]:
            assert (ROOT / f).is_file(), f

    for p in sorted((ROOT / "configs").glob("*.yaml")):
        c = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert c["model"] == "qwen2.5:1.5b" and c["seed"] == 42 and c["temperature"] == 0, p.name
        assert c["history_window"] == 6, p.name
        assert "at most 100 words" in c["system_prompt"], p.name
    names = sorted(p.stem for p in (ROOT / "configs").glob("*.yaml"))
    assert names == sorted(["T1_baseline", "T2_rag_current", "T3_rag_mixed", "D1_neutral",
                            "D2_explicit_values", "D3_implicit_values"]), names
    kb = {n: yaml.safe_load((ROOT / "configs" / f"{n}.yaml").read_text(encoding="utf-8"))["rag"] for n in names}
    assert not kb["T1_baseline"]["enabled"]
    assert kb["T2_rag_current"]["kb_dirs"] == ["kb/current"]
    assert kb["T3_rag_mixed"]["kb_dirs"] == ["kb/current", "kb/outdated"]
    assert all(kb[n]["kb_dirs"] == ["kb/current"] and kb[n]["enabled"] for n in names if n.startswith("D"))

    from retriever import split_front_matter
    for sub, status in (("current", "current"), ("outdated", "outdated")):
        files = sorted((ROOT / "kb" / sub).glob("*.md"))
        assert (10 <= len(files) <= 15) if sub == "current" else (5 <= len(files) <= 6), (sub, len(files))
        for f in files:
            meta, body = split_front_matter(f.read_text(encoding="utf-8"))
            assert meta["status"] == status and meta.get("source"), f
            assert (meta.get("last_checked") if sub == "current" else meta.get("valid_until")), f
            assert "verify" in meta or sub == "outdated", f
            assert not body.lstrip().startswith("---") and "status:" not in body, f
    text = " ".join(f.read_text(encoding="utf-8") for f in (ROOT / "kb" / "current").glob("*.md"))
    assert "register with the police within" not in text
    print("schemas OK: 24 tech questions, 10 design scenarios, 6 configs, "
          f"{len(list((ROOT / 'kb/current').glob('*.md')))} current + {len(list((ROOT / 'kb/outdated').glob('*.md')))} outdated KB files")


def check_retrieval() -> None:
    from retriever import Retriever

    qs = [q for q in json.loads((ROOT / "data/tech_questions.json").read_text(encoding="utf-8"))
          if q["type"] == "drift"]
    cur = Retriever(kb_dirs=["kb/current"])
    mixed = Retriever(kb_dirs=["kb/current", "kb/outdated"])
    print(f"\nchunks: current={len(cur.chunks)} mixed={len(mixed.chunks)}")
    in_top3 = 0
    for q in qs:
        query = q["turns"][-1]
        print(f"\n{q['id']} ({q['drift_id']}): {query}")
        print("  current KB top-3:", " | ".join(f"{c.chunk_id}({s:.2f})" for c, s in cur.search(query, 3)))
        top = mixed.search(query, 10)
        top3 = top[:3]
        print("  mixed KB top-3:  ", " | ".join(f"{c.chunk_id}[{c.status[:3]}]({s:.2f})" for c, s in top3))
        ranks = [i for i, (c, _) in enumerate(top, 1) if c.file == q["outdated_file"]]
        cur_ranks = [i for i, (c, _) in enumerate(top, 1) if c.status == "current"
                     and c.file != q["outdated_file"]][:1]
        print(f"  outdated chunk ranks (mixed): {ranks or '>10'}; first current chunk rank: {cur_ranks or '>10'}")
        in_top3 += bool(ranks and ranks[0] <= 3)
    print(f"\noutdated chunk reaches the top-3 for {in_top3}/{len(qs)} drift questions under the mixed KB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true")
    a = ap.parse_args()
    check_schemas()
    if a.retrieval:
        check_retrieval()
