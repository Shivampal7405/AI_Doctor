# OPD Scribe

A scribe for doctors in busy Indian OPDs. It listens to the whole consultation, shows a live
transcript, drafts a SOAP note, helps with drugs and doses, and prints only what the doctor approves.

Deliverables for the assignment: a working hosted link (live for one week) and a list of assumptions.
Deadline: Sunday 27 December 2026, 11:59 PM. Never use real patient data.

## Working agreement

- Build one step at a time. Test a step before starting the next.
- Plan first; write code only when the user asks for it.
- All code in Python.
- Production quality, SOLID, first principles, and the simplest thing that works (no speculative layers).
- Follow the folder structure below.

## Structure

```
main.py               builds the FastAPI app and mounts the screen; no logic
config.py             the only place that reads environment variables
api/                  web layer: routes and Gradio screen
  transcript.py  problems.py  soap.py  drugs.py  approve.py
  context.py          what the screen sections share
  providers.py        OpenAI or Groq: one choice for transcription, problems and SOAP
llm/                  shared structured LLM call and quote check
problems/  soap/      one logic folder per feature
review/               approval rules and the printed page: no web or UI imports
transcript/           transcription logic only: no web or UI imports
  audio.py            to 24 kHz mono PCM16, pause detection
  session.py          OpenAI Realtime WebSocket session
  chunked.py          file-upload transcription (Whisper on Groq)
rag/                  drug reference: retrieval, answer, judge, evaluation
  ingest.py           NFI PDF -> data/nfi.json
  documents.py        formulary and uploads -> passages
  retriever.py        BM25 + semantic, rank fusion, LLM reranker, drug-name filter
  vectorstore.py      Qdrant local mode
  answer.py           answer from passages, code checks, LLM judge
  consult.py          medicines the doctor named
  evaluate.py         precision, recall, MRR on data/golden.json
data/                 nfi.json, aliases.json, golden.json, eval_report.json (vector_db/ is not committed)
tests/
```

A new feature gets its own logic folder (for example `soap/`, `rag/`) plus one file in `api/`.

## Run

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # then add OPENAI_API_KEY
python main.py                # http://127.0.0.1:8000 (HOST and PORT override)
python -m tests.test_transcript
```

## Step 1: transcription

Flow: browser mic -> Gradio stream (every 0.5 s) -> `LiveTranscriber.feed` -> OpenAI -> textbox.

- Endpoint: `wss://api.openai.com/v1/realtime?intent=transcription`
- Model: `gpt-live-transcribe` (override with `TRANSCRIBE_MODEL`), languages `en` and `hi`.
- That model has no server turn detection, so we send `commit` after a 0.7 s pause or 15 s of speech.
- It returns no speaker labels, word timestamps or confidence scores.
- Events are matched by `item_id`; completion order is not guaranteed.
- On stop: commit the last words, wait up to 4 s for them, close.
- A session is capped at 20 minutes to limit cost.
- Recording is available only after the consent box is ticked.
- `APP_ACCESS_CODE` puts a login in front of the whole app. Set it before hosting publicly.
- OpenAI error details are logged on the server, never shown on screen.

Provider choice (`api/providers.py`) covers the whole session. Groq is offered only when
`GROQ_API_KEY` is set: Whisper for speech, `openai/gpt-oss-120b` (`GROQ_NOTE_MODEL`) for problems
and SOAP. Its free token limit is small, so long consultations may hit it. Whisper It sends pieces of
12-28 s (free limits are low); a failed piece leaves a visible gap in the transcript.

Status: OpenAI live checked with computer-generated speech. Groq not tried (no key). The browser microphone was
checked in Chrome with fake audio. The current OpenAI key cannot use file transcription (missing scope).

## Step 2: what was found

`problems/extractor.py` sends the transcript to the LLM (`NOTE_MODEL`, fixed JSON schema) and gets
back four lists: warning signs, problems, tests (ordered / only if needed / report discussed) and
doctor's instructions. Denied, relative's and only-asked items are left out. Each item has a quote,
checked in code against the transcript. Warnings are the one place the model may notice something the
doctor did not call serious; they are labelled as such, and an empty list is not reassurance.
`api/problems.py` shows the tables. Editing the transcript clears them. Test: `python -m tests.test_problems`.

## Step 3: SOAP note

`soap/writer.py` returns fixed sub-headings, each a list of lines with a quote. `render` makes
editable plain text; unverified lines are marked [CHECK]. `api/soap.py` shows it, with the quotes
in a fold-out table. Test: `python -m tests.test_soap`.

## Step 4: drug reference (RAG)

Reference: National Formulary of India 2011 (467 entries) plus the doctor's uploads (PDF, TXT, MD;
this session only; scanned PDFs do not work). `api/drugs.py` shows it: check the doses said in the
consultation, or type a question.

Flow: drug-name filter -> BM25 + `text-embedding-3-small` (Qdrant) -> rank fusion -> LLM reranker ->
answer with quotes -> code checks (quotes and numbers are in the source) -> LLM judge. An answer that
fails any step is not shown. Semantic search needs OpenAI; Groq sessions use BM25 and the reranker.

`python -m rag.evaluate` on 20 questions (latest run is in `data/eval_report.json`): hybrid + rerank
precision@1 1.0, recall@5 0.97, MRR 1.0; semantic alone 0.85, 0.87, 0.89; BM25 alone 0.45, 0.69, 0.56.
Precision@5 is about 0.33 because most questions have only one relevant entry.

Status: checked through the running app with OpenAI and made-up consultations. Upload through the
browser and Groq are not tried. Test: `python -m tests.test_rag`.

## Step 5: one button, approve and print

"Process consultation" runs findings, SOAP note and dose check together. The medicines table is filled
with what the doctor said, never from the reference. `review/prescription.py` refuses approval when: no
note, [CHECK] lines left, doctor name, registration number, patient name or age missing, a medicine
without a dose, a child (under 18) without weight, or the confirm box unticked. Any edit cancels the
approval; Print prints only the approved preview. Doctor details are kept in the browser only.

Status: the whole journey, including the browser microphone (fake audio), passed in Chrome.
Test: `python -m tests.test_review`.

## Planned next

**Deploy** on an always-running host (audio passes through our server, so not serverless). Set
`HOST=0.0.0.0`, `APP_ACCESS_CODE` and the API keys there (`render.yaml`).

## Safety rules (must hold in every later step)

1. Record only what was said. Never invent a finding, vital, diagnosis, drug or dose.
2. Every SOAP line carries the exact transcript words; flag it if they are not found.
3. Keep negations: "no fever" never becomes "fever".
4. Drug facts come only from retrieved passages of the reference, and pass the code checks and the
   judge. Nothing enters a prescription unless the doctor puts it there.
5. A named drug is matched by exact name (with a brand list); another drug's entry is never used.
6. Missing from the reference, or not verified, is said plainly and no answer is shown.
7. Child with no weight recorded: the dose is not approved.
8. Nothing prints without doctor approval, and any edit cancels the approval.
9. No patient data is stored on the server.

## Assumptions (keep updating; this is submitted)

- One doctor, one patient per recording, on Chrome with internet.
- Consultations are in Hindi, English or a mix.
- The patient consents before recording.
- Speakers are not labelled by transcription; the note step works out who is talking.
- Audio is sent to OpenAI (or Groq, if chosen) for transcription; we do not save it.
- The transcript is sent to the chosen provider to find problems and write the note.
- The formulary is from 2011: newer drugs and changed advice are missing, and some common drugs
  (for example plain cetirizine) are not found. A doctor must confirm every dose.
- The brand-name list is small and written by the developer.
- The 20 test questions were labelled by the developer, not a doctor, so the scores are only indicative.
- The judge is the same model as the one that answers, so both can share a mistake.
- Questions, consultation text and uploaded documents are sent to the chosen AI provider.
