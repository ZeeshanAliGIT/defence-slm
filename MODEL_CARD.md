# Model Card: Defence Document Assistant

## Overview
A small offline system for defence procurement documents. It combines an embedding model with
simple rules, plus an optional small generative model.

## Components
| Component | Model / method | Role |
|---|---|---|
| Embeddings | sentence-transformers all-MiniLM-L6-v2 (22M parameters, not fine-tuned) | Meaning comparison |
| Acronym expander | Cosine similarity between sentence and short meaning descriptions | Choose the meaning |
| Summariser | Extractive, centrality ranking, top 5 sentences | No new facts |
| Q&A | MiniLM retrieval (top 3), then optional Qwen2.5-1.5B-Instruct via Ollama | Answer from context |

No model was trained or fine-tuned by me. Qwen runs unmodified.

## Intended use
Helping a reader understand acronym-heavy, public defence procurement text offline. It is a
demonstrator, not a decision tool. It should not be used for classified material or any decision
that needs verified accuracy.

## Out of scope
Medical, legal or general-knowledge questions. The app refuses questions with low similarity to
the supplied document.

## Data
- Test set: [[119]] rows. [[75]] sentences mined from DAP 2020, the rest written by me
  (civilian examples, extra defence examples, no-acronym controls). Labelled by me.
- Refusal test: [[20]] questions, labelled refuse or answer.
- Sources and licences: `data/sources.csv`.

## Results
| Measure | Result |
|---|---|
| Acronym accuracy | [[xx%]] |
| Civilian rows wrong | [[xx%]] |
| Refusal test | [[xx/20]] |
| Hallucination (Qwen, 5 questions, manual) | [[x/5]] |

## Limitations and risks
- Qwen answers can contain invented content. Only numbers are checked automatically.
- Thresholds were tuned informally on the same data used for reporting, so results are optimistic.
- Small test set, with few GSQR examples. Extra lookup acronyms are untested.
- Retrieval uses single-sentence similarity and can return a related but unhelpful sentence.
- English only. Text PDFs only. Case-sensitive acronym matching.
- The refusal gate is a similarity cutoff. An off-topic question that shares words with the
  document may still be answered.

## Privacy and safety
Runs fully offline after setup. No data leaves the machine. Only public documents were used.

## AI-tool disclosure
AI coding assistance ([[tool names]]) was used for code and documentation drafting. I reviewed
and can explain all code.