"""The screen section for the drug reference (RAG)."""
import asyncio
from functools import partial

import gradio as gr

from llm import LLMError
from llm.client import OPENAI_URL
from rag.answer import answer
from rag.consult import medicines, question
from rag.documents import DocumentError, formulary, upload
from rag.retriever import Index, rerank
from rag.vectorstore import DB_PATH

from .context import Screen

BLANK = [["", ""]]
MAX_MEDICINES = 8
NOTICE = "Reference: National Formulary of India **2011** and your uploads. Old data: the doctor must confirm."


def quoted(text: str) -> str:
    """Show source and model text as plain text, not as markup."""
    return "".join("\\" + c if c in "\\`*_[]<>#|" else c for c in " ".join(text.split()))


def show(title: str, result) -> str:
    if not result.shown:
        return f"### {quoted(title)}\n⚠️ **Not verified, so no answer is shown.** {quoted(result.text)}"
    lines = [f"### {quoted(title)}", quoted(result.text)]
    if result.verdict != "not asked":
        lines.append(f"**Compared with what was said:** {result.verdict}")
    lines += [f"- {quoted(p.source)}, page {p.page} ({quoted(p.title)}): “{quoted(q)}”" for p, q in result.citations]
    return "\n\n".join(lines)


def drug_panel(screen: Screen) -> None:
    """Dose check and the doctor's prescription table. Call inside a gr.Blocks."""
    providers, transcript, choice = screen.providers, screen.transcript, screen.choice
    base = Index(formulary(), db_path=DB_PATH)

    async def run(index: Index, text: str, name: str):
        p = providers[name]
        # Semantic search needs OpenAI embeddings, so Groq sessions search by keyword only.
        embed_key = p.api_key if p.url == OPENAI_URL else ""
        reranker = partial(rerank, api_key=p.api_key, model=p.model, url=p.url)
        passages, _ = await index.search(text, embed_key=embed_key, reranker=reranker)
        return await answer(index.explain(text), passages, p.api_key, p.model, p.url)

    def add(files, current):
        index, added, errors = current or base, [], []
        for path in files or []:
            try:
                added += upload(path)
            except DocumentError as error:
                errors.append(str(error))
        if added:
            index = index.extend(added)
        note = f"Added {len(added)} passages. They last only for this browser session." if added else ""
        return index if added else current, " ".join([note, *errors])

    async def ask_one(text, name, current):
        if len(text.strip()) < 5:
            return "Type a question first."
        try:
            return show(text, await run(current or base, text.strip(), name))
        except LLMError as error:
            return f"⚠️ {quoted(str(error))}"

    async def check_consultation(text, name, current):
        """Shows the medicines heard straight away, then each dose check as it finishes."""
        p = providers[name]
        try:
            patient, said = await medicines(text, p.api_key, p.model, p.url)
        except LLMError as error:
            yield f"⚠️ {quoted(str(error))}", BLANK
            return
        if not said:
            yield "No medicine was heard in the consultation.", BLANK
            return
        # What the doctor said, never what the reference says.
        table = [[m["name"], m["said"]] for m in said]
        titles = [f"{m['name']}: {m['said'] or 'no dose said'}" for m in said[:MAX_MEDICINES]]
        parts = [f"### {quoted(t)}\n_Checking against the reference…_" for t in titles]
        yield "\n\n".join(parts), table
        limit = asyncio.Semaphore(4 if p.url == OPENAI_URL else 1)  # Groq's free limits are small

        async def one(position, medicine):
            async with limit:
                try:
                    result = await run(current or base, question(medicine, patient), name)
                except LLMError as error:
                    return position, f"### {quoted(titles[position])}\n⚠️ Not checked. {quoted(str(error))}"
                return position, show(titles[position], result)

        for done in asyncio.as_completed([one(i, m) for i, m in enumerate(said[:MAX_MEDICINES])]):
            position, part = await done
            parts[position] = part
            yield "\n\n".join(parts), gr.skip()  # keep the doctor's edits to the table

    gr.Markdown("## Medicines")
    gr.Markdown("What you said, ready to edit. This table is what gets printed.")
    table = gr.Dataframe(value=BLANK, headers=["Medicine", "Dose, frequency, duration"], type="array",
                         column_count=2, interactive=True, wrap=True)
    screen.medicines = table
    gr.Markdown(f"### Dose check\n{NOTICE}")
    result = gr.Markdown()
    index = gr.State(None)  # this session's formulary plus uploads
    with gr.Accordion("Ask the reference, or add your own documents", open=False):
        gr.Markdown("Answers are options from the formulary. The doctor decides; nothing is added to the prescription.")
        query = gr.Textbox(label="Question", placeholder="e.g. adult dose of pantoprazole")
        ask_button = gr.Button("Ask")
        reply = gr.Markdown()
        files = gr.File(label="Your own documents (PDF, TXT, MD)", file_count="multiple",
                        file_types=[".pdf", ".txt", ".md"])
        loaded = gr.Markdown()

    files.upload(add, [files, index], [index, loaded])
    screen.process.click(check_consultation, [transcript, choice, index], [result, table])
    ask_button.click(ask_one, [query, choice, index], reply)
    query.submit(ask_one, [query, choice, index], reply)
    for source in (transcript, choice):
        source.change(lambda: ("", BLANK), None, [result, table], queue=False)
