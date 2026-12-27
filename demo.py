"""Guftagu, a local Gradio demo for a merged Qwen checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

UI = Path(__file__).resolve().parent / "ui"
FONTS = [
    UI / name for name in ("BalooBhaijaan2.ttf", "DMSans.ttf", "SourceSerif.ttf")
]


def chat_messages(history, prompt):
    if not prompt.strip() or len(history) % 2:
        raise ValueError("Expected a new question after complete turns")
    for index, message in enumerate(history):
        if message["role"] != ("user", "assistant")[index % 2]:
            raise ValueError("Expected alternating user and assistant turns")
    return history + [{"role": "user", "content": prompt.strip()}]


def load_chat(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.float16 if device == "cuda" else torch.float32,
            local_files_only=True,
        )
        .to(device)
        .eval()
    )

    def reply(history, prompt):
        turns = chat_messages(history, prompt)
        while True:
            tokens = tokenizer.apply_chat_template(
                turns, add_generation_prompt=True, return_tensors="pt", return_dict=True
            )
            length = tokens.input_ids.shape[-1]
            if length <= 1024:
                break
            if len(turns) == 1:
                raise ValueError("Please shorten your message to fit 1,024 tokens.")
            turns = turns[2:]
        stream = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        @torch.inference_mode()
        def generate():
            try:
                model.generate(
                    **tokens.to(device),
                    do_sample=False,
                    max_new_tokens=160,
                    eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id],
                    pad_token_id=tokenizer.pad_token_id,
                    streamer=stream,
                )
            except Exception:
                stream.end()
                raise

        with ThreadPoolExecutor(max_workers=1) as pool:
            generation = pool.submit(generate)
            text = ""
            for part in stream:
                if part:
                    text += part
                    yield text
            generation.result()

    return reply


def build(path):
    import gradio as gr

    reply = load_chat(path)
    html = (UI / "index.html").read_text().replace("{{checkpoint}}", escape(path.name))
    css = (UI / "style.css").read_text()
    for font in FONTS:
        css = css.replace("{{" + font.name + "}}", f"/gradio_api/file={font}")
    with gr.Blocks(
        title="Guftagu · گفتگو",
        analytics_enabled=False,
        fill_width=True,
        css=css,
        js=(UI / "chat.js").read_text(),
    ) as demo:
        gr.HTML(html, elem_id="guftagu", padding=False)
        gr.Button(visible=False).click(
            reply,
            inputs=[gr.JSON(visible=False), gr.Textbox(visible=False)],
            outputs=gr.Textbox(visible=False),
            api_name="chat",
            concurrency_limit=1,
        )
    return demo


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Local merged model and tokenizer directory",
    )
    cli.add_argument("--port", type=int, default=7860)
    args = cli.parse_args()
    build(args.model).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        pwa=True,
        show_api=False,
        allowed_paths=[str(font) for font in FONTS],
    )
