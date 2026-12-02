# Model Card — Defence SLM Acronym Disambiguator

## Model details

| Field | Value |
|---|---|
| Base model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding dimension | 384 |
| Parameters | ~22.7 M |
| Architecture | 6-layer MiniLM transformer + mean pooling |
| Runtime | CPU-only, no GPU required |
| Storage | ~90 MB (in `models/minilm/`) |
| Licence | Apache 2.0 (upstream) |
| Offline | Yes — loaded from local folder with `HF_HUB_OFFLINE=1` |

## Intended use

- Disambiguating five Indian defence acronyms — **AoN, ToT, L1, QR, GSQR** —
  against their civilian homographs (Area of Nursing, Training of Trainers,
  Level 1 support, QR code).
- Extractive search over DAP 2020 and similar MoD documents.
- Demonstrator / teaching artefact, **not** a production procurement tool.

## Out of scope

- Any acronym outside the five in the glossary.
- Legal or contractual decision-making.
- Multi-document reasoning or multi-hop QA.
- Languages other than English.

## How it works

For each acronym, the glossary stores a short **description** per sense:

```
AoN  -> "approval by competent authority to begin procurement..."   (defence)
     -> "hospital nursing department staff"                         (civilian)
```

Each description is embedded once at startup. At inference, the input
sentence is embedded and compared (cosine) against every sense vector for
every acronym present in the sentence. The argmax sense wins **if** its
similarity ≥ `EXPAND_THRESH = 0.15`; otherwise the label is `UNSURE`.

Refusal (in `answer()`) uses `REFUSAL_THRESH = 0.25` against the best matching
sentence in the source document.

## Evaluation

### Test set

`data/test_set.csv` — **119 rows**:

| Split | Count |
|---|---|
| Mined from DAP 2020 (defence) | 75 |
| Hand-written civilian meaning | 25 |
| Hand-written extra defence | 19 |
| No-acronym control rows | 10 |

Domain breakdown: **81 defence, 38 civilian, 10 none.**

### Metrics

| Metric | Result |
|---|---|
| Overall accuracy | **93.3%** |
| AoN | 96.9% (31/32) |
| ToT | 90.6% (29/32) |
| L1 | 90.6% (29/32) |
| QR | 94.4% (17/18) |
| GSQR | 100% (5/5 — small sample) |
| Civilian false-positive rate | **2.6%** (1/38) |
| Refusal (off-topic refused) | 3/10 |
| In-scope (correctly answered) | 10/10 |

## Known limitations

1. **Weak refusal.** DAP is encyclopedic (~7,600 sentences); off-topic
   queries like "What is the capital of France?" can score above 0.25 against
   generic sentences. Only 3/10 off-topic questions were refused.
2. **GSQR sample too small.** Five test rows → 100% accuracy is not
   statistically meaningful; do not report it as a headline number.
3. **Glossary is hand-authored.** The description text is the actual decision
   boundary; adding or rewording descriptions changes accuracy. The glossary
   in `app.py` and `eval.py` is kept **identical** to avoid drift.
4. **No training.** This is a zero-shot embedding approach. It has never
   been fine-tuned on defence text.
5. **Extractive only.** Answers are copied sentences — no paraphrase, no
   synthesis, no multi-sentence reasoning.
6. **Test set bias.** 75/119 rows are mined from one document (DAP 2020).
   The model may overfit to DAP's phrasing.

## Ethical considerations

- The source document is a **public** Government of India document; no
  confidential or export-controlled material is included.
- The tool is a demonstrator and must not be used to make procurement
  decisions.
- No personal data is processed.

## Reproduction

```powershell
python eval.py
```

Environment: Python 3.11, `sentence-transformers==6.3.0`,
`transformers==5.24.1`, `torch==2.11.0`, CPU only, Wi-Fi **off**.

Thresholds: `EXPAND_THRESH = 0.15`, `REFUSAL_THRESH = 0.25`.

## Citation

```
Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS.
Reimers, N. & Gurevych, I. (2019). Sentence-BERT. EMNLP.
Ministry of Defence, Government of India (2021).
  Defence Acquisition Procedure 2020 (amended Nov 2021).
```