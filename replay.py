"""Batch replay: feed a fixed JSON prompts file through one configuration and log every turn.

    python replay.py --prompts data/tech_questions.json --config configs/T1_baseline.yaml

Prompts file = JSON list of dialogues, each with an "id" and "turns" (list of user messages).
Each dialogue runs in a fresh session and is written to logs/<config>/<dialogue_id>.json, so a re-run
overwrites the same file; with temperature 0 and a fixed seed the bot text is identical.

Overrides for the variance check (re-run T2 with other seeds at temperature 0.7, top_p 0.9):

    python replay.py --prompts data/tech_questions.json --config configs/T2_rag_current.yaml \
        --seed 1 --temperature 0.7 --top_p 0.9 --out logs/variance/seed1
"""
import argparse
import json
import time
from pathlib import Path

from chatbot import Chatbot, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay a fixed prompt set through one config")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="output dir (default: logs/<config name>/)")
    ap.add_argument("--limit", type=int, default=None, help="only run the first N dialogues")
    ap.add_argument("--ids", nargs="*", default=None, help="only run these dialogue ids")
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument("--temperature", type=float, default=None, help="override the config temperature")
    ap.add_argument("--top_p", type=float, default=None, help="override/set nucleus sampling top_p")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for key in ("seed", "temperature", "top_p"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    out = Path(args.out) if args.out else Path("logs") / cfg["name"]
    dialogues = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if args.ids:
        dialogues = [d for d in dialogues if d["id"] in args.ids]
    if args.limit:
        dialogues = dialogues[: args.limit]

    bot = Chatbot(cfg, log_dir=out, verbose=True)
    t_start = time.perf_counter()
    for i, d in enumerate(dialogues, 1):
        sid = bot.new_session(f"{cfg['name']}_{d['id']}", log_stem=d["id"])
        bot.log["dialogue_id"] = d["id"]
        bot.log["prompts_file"] = Path(args.prompts).name
        print(f"\n=== [{i}/{len(dialogues)}] {sid} ===")
        for turn in d["turns"]:
            bot.reply(turn)
    print(f"\nDone: {len(dialogues)} dialogues in {time.perf_counter() - t_start:.0f}s -> {out}/")


if __name__ == "__main__":
    main()
