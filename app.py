"""Optional Gradio web UI (the CLI in cli.py is the primary interface).

    pip install gradio
    python app.py --config configs/T2_rag_current.yaml
"""
import argparse

from chatbot import Chatbot


def main() -> None:
    import gradio as gr

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/T2_rag_current.yaml")
    args = ap.parse_args()
    bot = Chatbot(args.config)

    def respond(message, history):
        return bot.reply(message)

    def reset():
        bot.new_session()
        return []

    with gr.Blocks(title="CamStart") as demo:
        gr.Markdown(f"## CamStart assistant  \nconfig: `{bot.cfg['name']}`  | each page load / Reset = new session")
        chat = gr.ChatInterface(respond)
        gr.Button("Reset session").click(reset, None, chat.chatbot)
    demo.launch()


if __name__ == "__main__":
    main()
