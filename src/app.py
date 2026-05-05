from __future__ import annotations

from .generate import generate
from .retrieve import hybrid_search


def format_sources(chunks: list[dict[str, object]], preview_chars: int = 500) -> str:
    if not chunks:
        return "No passages retrieved."
    parts: list[str] = []
    for chunk in chunks:
        text = str(chunk.get("text") or "").strip().replace("\n", " ")
        if len(text) > preview_chars:
            text = text[:preview_chars].rstrip() + "..."
        parts.append(
            f"**[{int(chunk['id']):04d}] {chunk['source']} p.{chunk['page']}**\n\n{text}"
        )
    return "\n\n---\n\n".join(parts)


def ask(query: str, top_n: int = 5) -> tuple[str, str]:
    query = (query or "").strip()
    if not query:
        return "Enter a question about the paper corpus.", ""
    top_n = int(top_n)
    try:
        chunks = hybrid_search(query, top_n=top_n)
        answer = generate(query, chunks)
        return answer, format_sources(chunks)
    except FileNotFoundError as exc:
        return f"Missing index artifact: {exc}", ""
    except RuntimeError as exc:
        return f"Setup error: {exc}", ""


def create_demo():
    import gradio as gr

    with gr.Blocks(title="Ask My Papers") as demo:
        gr.Markdown("# Ask My Papers - Hybrid RAG over Robotics Literature")
        question = gr.Textbox(label="Question", lines=2)
        top_n = gr.Slider(label="Retrieved passages", minimum=3, maximum=10, value=5, step=1)
        button = gr.Button("Search", variant="primary")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Answer")
                answer = gr.Markdown()
            with gr.Column():
                gr.Markdown("### Retrieved Passages")
                sources = gr.Markdown()

        button.click(ask, inputs=[question, top_n], outputs=[answer, sources])
        question.submit(ask, inputs=[question, top_n], outputs=[answer, sources])
    return demo


if __name__ == "__main__":
    create_demo().launch()
