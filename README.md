# Defence SLM — Offline Acronym Disambiguation & Document Assistant

A small, fully offline semantic-search tool over Indian defence procurement
documents. Given a sentence containing a defence acronym (AoN, ToT, L1, QR,
GSQR), it picks the correct expansion using sentence embeddings — and
correctly rejects the *civilian* meaning of the same acronym in non-defence
contexts.

## What it does

- **Acronym disambiguation** — `expand(text)` returns, for every acronym in
  the sentence, the most likely expansion and a similarity score.
- **Summarisation** — `summarise(text)` extracts the k most central sentences.
- **Grounded answering with refusal** — `answer(question, document)` returns
  the best-matching sentence from a document, or refuses if the question is
  not related to the document.
- **Gradio demo** — `python app.py` opens a UI at `http://127.0.0.1:7860`.

## Offline by design

The model (`all-MiniLM-L6-v2`, 384-dim) is saved to `models/minilm/` once via
`download_model.py`, then every script loads it from that local folder.
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are set in `eval.py` so any
accidental network call fails fast. **The tool runs with Wi-Fi disabled.**

## Quick start

```powershell
python -m venv venv
venv\Scripts\activate
pip install sentence-transformers pymupdf gradio

python download_model.py

python app.py
```

Open `http://127.0.0.1:7860`. Example query:

```
The AoN for the rifles was granted and ToT is included.
```

## Evaluation

```powershell
python eval.py
```

Writes `eval_results.csv` and `failures.csv`.

### Results on `data/test_set.csv` (119 rows)

| Metric | Value |
|---|---|
| Overall accuracy | **93.3%** (111/119) |
| AoN | 96.9% (31/32) |
| ToT | 90.6% (29/32) |
| L1 | 90.6% (29/32) |
| QR | 94.4% (17/18) |
| GSQR | 100% (5/5 — small sample) |
| Civilian false-positive rate | **2.6%** (1/38) |
| Refusal / in-scope | 65.0% (13/20; refuse_ok=3/10, answer_ok=10/10) |

**Note on refusal:** the model refuses only 3 of 10 off-topic questions
because DAP 2020 contains ~7,600 sentences covering many topics; generic
queries match above the 0.25 cosine threshold. Raising `REFUSAL_THRESH` to
~0.35 would improve this at the cost of more false refusals on genuine
questions. The in-scope side (answer_ok=10/10) is already strong.

## Project layout

```
defence-slm/
├── app.py
├── eval.py
├── download_model.py
├── models/minilm/
├── data/
│   ├── DAP2020.pdf
│   ├── test_set.csv
│   ├── refusal_test.csv
│   └── sources.csv
├── eval_results.csv
├── failures.csv
├── MODEL_CARD.md
└── README.md
```

## Data provenance

| Source | URL | Licence |
|---|---|---|
| Defence Acquisition Procedure 2020 (Nov 2021) | https://mod.gov.in/dod/index.php/defence-procurement-proc--dap | Government of India public document |

## Limitations

- **GSQR has only 5 test rows** and only one expansion in the glossary — the
  100% score is not statistically meaningful.
- **Refusal is the weakest metric** (3/10 off-topic questions refused). DAP's
  breadth makes cosine-threshold refusal unreliable; a dedicated classifier
  or an LLM-based relevance check would be needed in production.
- **No generative model.** Answers are extractive (nearest sentence), so
  multi-sentence reasoning is out of scope.
- **One document.** All mined test rows come from DAP 2020; results may not
  generalise to other MoD documents until the test set is broadened.

## Reproducing the test set

```powershell
python use_dap.py
python clean_testset.py
python add_civilian.py
python add_none.py
python eval.py
```