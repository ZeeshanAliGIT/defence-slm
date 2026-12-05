# Defence Document Assistant (offline)

An offline assistant for Indian defence procurement text. It does three things:

1. **Acronym expander**: picks the right meaning of an ambiguous acronym from its sentence
   (e.g. AoN = Acceptance of Necessity vs Area of Nursing).
2. **Extractive summariser**: copies the most central sentences word for word, so it adds no new facts.
3. **Question answering with refusal**: retrieves the 3 most relevant sentences, refuses off-topic
   questions, and (optionally) rewrites the answer with Qwen2.5-1.5B through Ollama.

Everything runs locally. Internet is needed only once, for setup.

## Setup

1. Install packages:
   `pip install sentence-transformers pymupdf gradio ollama`
2. Save the embedding model (needs internet once):
   `python download_model.py`
3. Optional, for Qwen answers: install Ollama from https://ollama.com/download, then run
   `ollama pull qwen2.5:1.5b` once. Without Ollama, the demo still works and shows the retrieved
   source sentences instead.
4. For `eval.py` only: download DAP 2020 from mod.gov.in and save it as `data/DAP2020.pdf`.
   (It is not in this repo because of its size.)

## Run

- Demo: `python app.py` and open the printed local link. Paste text or upload a text-based PDF.
- Evaluation: `python eval.py` (writes `failures.csv`, `hallucination_results.csv`).

## Files

| File | Purpose |
|---|---|
| `app.py` | Gradio demo |
| `eval.py` | Evaluation |
| `download_model.py` | One-time download of all-MiniLM-L6-v2 to `models/minilm` |
| `data/test_set.csv` | [[119]] labelled test rows |
| `data/refusal_test.csv` | [[20]] questions, labelled refuse/answer |
| `data/sources.csv` | Origin and licence of every data source |
| `failures.csv` | Every wrong prediction from the last eval run |
| `MODEL_CARD.md`, `report.pdf` | Documentation |

## Results (from `python eval.py`)

| Measure | Result |
|---|---|
| Acronym accuracy (all rows) | [101/119 = 84.87% ] |
| Civilian rows given a wrong meaning | [[4/38 = 10.53%]] |
| Refusal test | [[14/20 = 70.00% ]] |
| Hallucination check (Qwen, 5 questions, manually labelled) | [[0 of 5]] |

## Honest limitations

- The summary is extractive, so it generates no new claims. Retrieval can still pick a
  misleading sentence.
- Q&A answers rewritten by Qwen are NOT extractive. The only automatic check rejects answers that
  contain numbers missing from the source. Other invented words, names or acronyms can get through.
- The hallucination check covers 5 questions labelled by hand, so it is not statistically meaningful.
- The thresholds (0.15 for UNSURE, 0.25 for refusal) were chosen informally, and not on a separate
  tuning split. The reported numbers may be optimistic.
- Only 5 acronyms are disambiguated by context and tested. The 15 extra acronyms in `LOOKUP` are plain
  dictionary lookups with no test rows, so their accuracy is not measured.
- Acronym matching is case-sensitive. A badly OCR'd "AON" is missed.
- GSQR has only [[5]] test rows, so its score is unreliable.
- Only text-based or searchable PDFs are supported. Image-only scans are not.
- Citations show the retrieved sentences, not page numbers.

## Data and licences

See `data/sources.csv`. The main source is the Defence Acquisition Procedure 2020 (Ministry of
Defence, Government of India, public document). Civilian-meaning sentences and extra defence
sentences were written by the author.

## AI-tool disclosure

I defined the project scope, chose the approach (embedding-based acronym disambiguation,
an extractive summariser, and use of a generative model), and built the test sets.
I used Claude to help write and simplify the code, draft some test sentences, and structure
the documentation. I reviewed all of the code, can explain how each part works, and checked
every test label myself.
