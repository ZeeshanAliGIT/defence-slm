import os, re
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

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
EXPAND_THRESH = 0.15
REFUSAL_THRESH = 0.25

SENSE_VEC = {ac: model.encode([desc for _, desc in senses]) for ac, senses in GLOSSARY.items()}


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
    return "\n".join(lines) or "No known acronyms found."

def summarise(text, k=5):
    sents = [s for s in split_sentences(text) if len(s.split()) > 6]
    if len(sents) <= k:
        return " ".join(sents)
    vecs = model.encode(sents)
    centrality = util.cos_sim(vecs, vecs.mean(0, keepdims=True)).ravel()
    top = sorted(centrality.argsort(descending=True)[:k].tolist())
    return " ".join(sents[i] for i in top)

def answer(question, text):
    sents = [s for s in split_sentences(text) if len(s.split()) > 3]
    scores = util.cos_sim(model.encode(question), model.encode(sents))[0]
    if scores.max() < REFUSAL_THRESH:
        return "I can only assist with questions about this document."
    return sents[int(scores.argmax())]


def run(text, pdf_file, question):
    if pdf_file:
        text = " ".join(p.get_text() for p in pymupdf.open(pdf_file))
    if not text or not text.strip():
        return "Please paste text or upload a PDF.", "", ""
    reply = answer(question, text) if question and question.strip() else "(no question asked)"
    return expand(text), summarise(text), reply


demo = gr.Interface(
    fn=run,
    inputs=[gr.Textbox(lines=8, label="Document text"),
            gr.File(label="...or upload a PDF", type="filepath"),
            gr.Textbox(label="Question about the document (optional)")],
    outputs=[gr.Textbox(label="Acronym expansions"),
             gr.Textbox(label="Summary (extractive, no added facts)"),
             gr.Textbox(label="Answer")],
    title="Defence Document Assistant (offline)",
)

if __name__ == "__main__":
    demo.launch()