"""Interactive multi-turn command-line interface.

    python cli.py --config configs/T2_rag_current.yaml

Commands: /reset  start a new session (memory cleared)   /quit  exit
"""
import argparse

from chatbot import Chatbot, OllamaUnavailable, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description="CamStart command-line chat")
    ap.add_argument("--config", default="configs/T2_rag_current.yaml")
    ap.add_argument("--log-dir", default=None, help="where session JSON logs are written (default: logs/)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top_p", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    for key in ("seed", "temperature", "top_p"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    try:
        bot = Chatbot(cfg, log_dir=args.log_dir)
    except OllamaUnavailable as e:
        raise SystemExit(f"Error: {e}")
    print(f"CamStart ({bot.cfg['name']}, {bot.log['model']}, Ollama {bot.log['ollama_version']}). "
          "Type /reset for a new session, /quit to exit.")
    print(f"Session: {bot.session_id}\n")

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            sid = bot.new_session()
            print(f"-- new session {sid}; previous conversation forgotten --\n")
            continue
        answer = bot.reply(user)
        t = bot.log["turns"][-1]
        print(f"{t['user_timestamp'][11:]} User: {user}")
        print(f"{t['timestamp'][11:]} Bot: {answer}\n")
    print(f"Log saved in {bot.log_dir}/{bot.session_id}.json")


if __name__ == "__main__":
    main()
