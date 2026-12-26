# OPD Scribe: assumptions and choices

## What I learned about the problem

- Consultations are very short. A widely reported 2017 international review put India's primary care
  average near [two minutes](https://medicaldialogues.in/doctors-in-india-see-patients-for-just-two-minutes-study);
  a [single-site 2024 study](https://doaj.org/article/eddf9f61ef654d8ea8c61cea48214dd9) measured 6.5 minutes.
- Scribes get dropped when fixing the draft costs more than typing. In an
  [Indian OPD deployment](https://arxiv.org/html/2612.13360), of 15 doctors interviewed 3 were still using
  it, 5 had narrowed their use and 7 had stopped. Reported reasons included slow correction, long prose,
  missed or changed history, brand names and printing failures.
- Prescriptions are expected to be legible, dated and signed, with the doctor's registration number and
  preferably generic names in capitals
  ([NMC reminder, as reported](https://news.careers360.com/nmc-medical-colleges-directive-sub-committee-dtc-monitor-prescription-legible-handwriting-generic-drugs-right-to-health)).

So the goal is not the longest note. It is a short one that is quick to check, shows where each line came
from, and ends on paper.

## Who it is for and how it is used

- One doctor and one patient per recording, on a laptop with Chrome and internet.
- Consultations are in English, Hindi or a mix. Speakers are not labelled; the note step works out who spoke.
- The patient agrees before recording. The doctor can also type or paste the consultation.
- Flow: record, press one button, check, approve, print, next patient.

## What it must never get wrong

- It records only what was said. Each extracted line carries the words it came from; if they are not in
  the transcript it is marked, and approval is blocked until the doctor fixes it.
- "No cough" must never become "cough".
- The medicines table holds what the doctor said, never what a reference says.
- A dose is compared with the National Formulary of India (2011) or an uploaded document. The answer is
  shown only if its quotes and numbers are in the source and a second AI check agrees; otherwise it says so.
- Nothing prints without approval, and any edit cancels it. A child's prescription needs a weight.
- Speech recognition can merge numbers ("650, three times" was heard as "six fifty-three times" in testing),
  so the doctor must confirm every dose.

## What I left out

- Patient records, history across visits, billing and hospital system integration. Nothing about a patient
  is stored by the app.
- Automatic drug suggestions. The doctor can ask the reference a question and gets options; nothing is
  added to the prescription by itself.
- Automatic conversion of brand names to generic names. The doctor's wording is printed.

## Data and privacy

- Audio and text are sent to the chosen AI provider (OpenAI, or Groq's free tier). This demo is not for
  real patient data.
- The doctor's name and registration number are kept in the browser. Uploaded documents are removed from
  the server within about an hour.

## Limits I know about

- Tested with made-up consultations only. Speech was tested with computer-generated English audio; Hindi
  and Hinglish were tested as typed text, not as speech. No doctor has used or reviewed it.
- The formulary is from 2011: newer drugs and advice are missing, and some common ones (for example plain
  cetirizine) are not found. It does not check drug interactions or allergies against the prescription.
- The dose search scored well on 20 questions that I labelled myself (precision@1 1.00, recall@5 0.97).
  That measures finding the right entry, not clinical correctness.
- The checking AI is the same model as the answering one, so both can share a mistake.
- The list of warning signs can miss things.
- Groq's free limits are small; long consultations may hit them. OpenAI is the default.
