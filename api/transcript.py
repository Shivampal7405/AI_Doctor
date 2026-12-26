"""The web side of transcription: health route and the recording screen."""
import asyncio

import gradio as gr
from fastapi import APIRouter

from config import Settings
from transcript import TranscriptionError

from .context import Screen
from .providers import providers

router = APIRouter()


@router.get("/health")
def health():
    return {"status": "ok"}


def join(before: str, new: str) -> str:
    return "\n".join(part for part in (before.strip(), new) if part)


def close_later(transcriber) -> None:
    """Called by Gradio when a browser tab goes away."""
    if transcriber:
        try:
            asyncio.get_running_loop().create_task(transcriber.close())
        except RuntimeError:
            pass  # no running loop, so the process is shutting down


def build_screen(settings: Settings, panels=()) -> gr.Blocks:
    """`panels` are extra sections below the transcript, each built from a shared Screen."""
    options = providers(settings)

    async def begin(text, choice):
        transcriber = options[choice].new_transcriber()  # connects on first audio
        locked = gr.update(interactive=False)  # no switching provider mid-recording
        return transcriber, text, "● Listening", locked, locked

    async def hear(chunk, transcriber, before):
        if transcriber is None or chunk is None:
            return gr.skip(), gr.skip()
        try:
            await transcriber.feed(*chunk)
        except TranscriptionError as error:
            return gr.skip(), f"⚠️ {error}"
        return join(before, transcriber.text), f"⚠️ {transcriber.error}" if transcriber.error else "● Listening"

    async def end(transcriber, before):
        unlocked = gr.update(interactive=True)
        if transcriber is None:
            return None, unlocked, "", unlocked
        text = await transcriber.finish()
        status = f"⚠️ {transcriber.error}" if transcriber.error else "Stopped. Check the text."
        # One update for the box: listing it twice in the outputs left it locked.
        return None, gr.update(value=join(before, text), interactive=True), status, unlocked

    # Uploaded files are removed from the server within an hour.
    with gr.Blocks(title="OPD Scribe", delete_cache=(3600, 3600)) as screen:
        gr.Markdown("# OPD Scribe\nRecord or type the consultation, press **Process**, check, approve, print. "
                    "Demo only: do not use real patient data.")
        consent = gr.Checkbox(label="Patient has agreed to this consultation being transcribed")
        choice = gr.Radio(list(options), value=next(iter(options)), label="AI provider (for everything)",
                          visible=len(options) > 1)
        mic = gr.Audio(sources=["microphone"], streaming=True, type="numpy", visible=False, label="Microphone")
        status = gr.Markdown()
        text = gr.Textbox(label="Transcript (record, or type or paste here)", lines=10, max_lines=30, interactive=True)
        process = gr.Button("Process consultation", variant="primary")
        transcriber = gr.State(None, delete_callback=close_later)
        before = gr.State("")

        consent.change(lambda agreed: gr.update(visible=agreed), consent, mic)
        mic.start_recording(begin, [text, choice], [transcriber, before, status, text, choice])
        mic.stream(hear, [mic, transcriber, before], [text, status], stream_every=0.5, concurrency_limit=10)
        mic.stop_recording(end, [transcriber, before], [transcriber, text, status, choice])
        shared = Screen(screen, options, consent, text, choice, process)
        for panel in panels:
            panel(shared)
    screen.queue(default_concurrency_limit=10)  # several doctors at once
    return screen
