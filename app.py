import os, re
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

try:
    import ollama
except ImportError:
    ollama = None

import gradio as gr
import pymupdf
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("models/minilm")

GLOSSARY = {
    "AoN":  [("Acceptance of Necessity", "approval by competent authority to begin procurement of defence capital equipment"),
             ("Area of Nursing", "hospital nursing department staff")],
    "ToT":  [("Transfer of Technology", "vendor transfers manufacturing know-how to Indian industry in a contract"),
             ("Training of Trainers", "workshop to train teachers and instructors")],
    "L1":   [("Lowest bidder", "commercially lowest technically compliant tender bid, contract awarded"),
             ("Level 1 support", "first line IT helpdesk support")],
    "QR":   [("Qualitative Requirements", "required technical and operational specifications of equipment"),
             ("QR code", "scannable barcode image on phone")],
    "GSQR": [("General Staff Qualitative Requirements", "army equipment specification issued by General Staff")],
}

LOOKUP = {
    "RFP": "Request for Proposal",
    "TEC": "Technical Evaluation Committee",
    "CNC": "Contract Negotiation Committee",
    "DAC": "Defence Acquisition Council",
    "DAP": "Defence Acquisition Procedure",
    "DPM": "Defence Procurement Manual",
    "AMC": "Annual Maintenance Contract",
    "OEM": "Original Equipment Manufacturer",
    "EMD": "Earnest Money Deposit",
    "PBG": "Performance Bank Guarantee",
    "IDDM": "Indigenously Designed, Developed and Manufactured",
    "ATP": "Acceptance Test Procedure",
    "CFA": "Competent Financial Authority",
    "DPSU": "Defence Public Sector Undertaking",
    "CCS": "Cabinet Committee on Security",
}

EXPAND_THRESH = 0.15
REFUSAL_THRESH = 0.25
LLM = "qwen2.5:1.5b"

SENSE_VEC = {ac: model.encode([d for _, d in s]) for ac, s in GLOSSARY.items()}


def split_sentences(text):
    return re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))


def expand(text):
    lines = []
    for sentence in split_sentences(text):
        for ac in GLOSSARY:
            if re.search(rf"\b{ac}\b", sentence):
                scores = util.cos_sim(model.encode(sentence), SENSE_VEC[ac])[0]
                best = int(scores.argmax())
                meaning = GLOSSARY[ac][best][0] if scores[best] >= EXPAND_THRESH else "UNSURE"
                lines.append(f"{ac} = {meaning}  (score {float(scores[best]):.2f})")
        for ac, meaning in LOOKUP.items():
            if re.search(rf"\b{ac}\b", sentence):
                lines.append(f"{ac} = {meaning}  (dictionary lookup)")
    return "\n".join(lines) or "No known acronyms found."


def summarise(text, k=5):
    sents = [s for s in split_sentences(text) if len(s.split()) > 6]
    if len(sents) <= k:
        return " ".join(sents)
    vecs = model.encode(sents)
    centrality = util.cos_sim(vecs, vecs.mean(0, keepdims=True)).ravel()
    top = sorted(centrality.argsort(descending=True)[:k].tolist())
    return " ".join(sents[i] for i in top)

def summarise_qwen(text, max_chars=6000):
    if ollama is None or not text.strip():
        return "(Qwen not available)"
    source = re.sub(r"\s+", " ", text)[:max_chars]      # long PDFs: only the first part
    try:
        r = ollama.chat(
            model=LLM,
            messages=[
                {"role": "system", "content":
                 "Summarise the text in 3 to 5 short sentences. Use only facts in the text. Do not add anything."},
                {"role": "user", "content": source},
            ],
            options={"temperature": 0.1, "num_predict": 200},
        )
        out = r["message"]["content"].strip()
    except Exception:
        return "(Qwen not running)"
    numbers = re.findall(r"\b\d+(?:\.\d+)?%?\b", out)
    if any(n not in source for n in numbers):
        return "(Rejected: contained numbers not in the source)"
    return out


def answer(question, text):
    sents = [s for s in split_sentences(text) if len(s.split()) > 3]
    if not sents:
        return "No document content available."

    scores = util.cos_sim(model.encode(question), model.encode(sents))[0]
    if scores.max() < REFUSAL_THRESH:
        return "I can only answer questions supported by this document."

    top = scores.argsort(descending=True)[:3].tolist()
    context = "\n".join(sents[i] for i in top)

    if ollama is None:
        return context + "\n\n(Qwen not installed, showing source sentences only)"
    try:
        response = ollama.chat(
            model=LLM,
            messages=[
                {"role": "system", "content":
                 "Answer using only the supplied context. "
                 "Do not add outside facts. If insufficient, say insufficient evidence."},
                {"role": "user", "content":
                 f"Question: {question}\nContext:\n{context}"},
            ],
            options={"temperature": 0.1, "num_predict": 150},
        )
        generated = response["message"]["content"].strip()
    except Exception:
        return context + "\n\n(Qwen not running, showing source sentences only)"

    if not generated or "insufficient evidence" in generated.lower():
        return context

    numbers = re.findall(r"\b\d+(?:\.\d+)?%?\b", generated)
    if any(n not in context for n in numbers):
        return context

    return generated + "\n\nSources:\n" + context


def run(text, pdf_file, question):
    if pdf_file:
        text = " ".join(p.get_text(sort=True) for p in pymupdf.open(pdf_file))
    if not text or not text.strip():
        return "Please paste text or upload a PDF.", "", "", ""
    reply = answer(question, text) if question and question.strip() else "(no question asked)"
    return expand(text), summarise(text), summarise_qwen(text), reply


demo = gr.Interface(
    fn=run,
    inputs=[gr.Textbox(lines=8, label="Documen text"),
            gr.File(label="...or upload a PDF", type="filepath"),
            gr.Textbox(label="Question about the document (optional)")],
    outputs=[gr.Textbox(label="Acronym expansions"),
             gr.Textbox(label="Summary (extractive, no added facts)"),
             gr.Textbox(label="Qwen rewrite (may contain errors)"),
             gr.Textbox(label="Answer")],
    title="Defence Document Assistant (offline)",
)

if __name__ == "__main__":
    demo.launch()