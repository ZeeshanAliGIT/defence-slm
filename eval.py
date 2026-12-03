import os, re, csv
from collections import defaultdict
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pymupdf
try:
    import ollama
except ImportError:
    ollama = None
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("models/minilm")
LLM = "qwen2.5:1.5b"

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
SENSE_VEC = {ac: model.encode([d for _, d in s]) for ac, s in GLOSSARY.items()}


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def expand(sentence, ac):
    scores = util.cos_sim(model.encode(sentence), SENSE_VEC[ac])[0]
    best = int(scores.argmax())
    return GLOSSARY[ac][best][0] if scores[best] >= EXPAND_THRESH else "UNSURE"


stats = defaultdict(lambda: [0, 0])
failures = []
civilian_total = civilian_wrong = 0

for r in read_csv("data/test_set.csv"):
    ac, sentence = r["acronym"].strip(), r["sentence"].strip()
    gold = r["correct_expansion"].strip()

    if ac == "NONE":
        gold = "NONE"
        pred = "NONE" if not any(re.search(rf"\b{x}\b", sentence) for x in GLOSSARY) else "WRONG"
    elif ac in GLOSSARY and re.search(rf"\b{ac}\b", sentence):
        pred = expand(sentence, ac)
    else:
        pred = "MISSED"

    stats[ac][1] += 1
    stats[ac][0] += pred == gold
    if pred != gold:
        failures.append([ac, gold, pred, sentence])

    if r["gold_domain"].strip() == "civilian":
        civilian_total += 1
        civilian_wrong += pred != gold

total = sum(t for c, t in stats.values())
correct = sum(c for c, t in stats.values())

print("\n===== ACRONYM EVALUATION =====")
print(f"Accuracy: {correct}/{total} = {correct/total:.2%}")
for ac, (c, t) in stats.items():
    print(f"  {ac}: {c}/{t} = {c/t:.2%}")
if civilian_total:
    print(f"Civilian error rate: {civilian_wrong}/{civilian_total} = {civilian_wrong/civilian_total:.2%}")

with open("failures.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["acronym", "gold", "predicted", "sentence"])
    w.writerows(failures)

with pymupdf.open("data/DAP2020.pdf") as pdf:
    text = re.sub(r"\s+", " ", " ".join(p.get_text() for p in pdf))

sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) > 6]
doc_vecs = model.encode(sentences, batch_size=64, show_progress_bar=True)


def retrieve(question, k=3):
    scores = util.cos_sim(model.encode(question), doc_vecs)[0]
    ids = scores.argsort(descending=True)[:k]
    return "\n".join(sentences[int(i)] for i in ids), float(scores.max())


correct_refusal = total_refusal = 0
for r in read_csv("data/refusal_test.csv"):
    _, score = retrieve(r["question"], 1)
    prediction = "answer" if score >= REFUSAL_THRESH else "refuse"
    correct_refusal += prediction == r["expected"].strip()
    total_refusal += 1

print("\n===== REFUSAL EVALUATION =====")
if total_refusal:
    print(f"Accuracy: {correct_refusal}/{total_refusal} = {correct_refusal/total_refusal:.2%}")

print("\n===== QWEN SLM EVALUATION =====")
questions = [
    "What is Acceptance of Necessity?",
    "What is the purpose of GSQR?",
    "Explain L1 in defence procurement.",
    "What is Transfer of Technology?",
    "What do Qualitative Requirements specify?",
]

results = []
for q in questions:
    context, _ = retrieve(q)
    if ollama is None:
        answer = "OLLAMA NOT AVAILABLE"
    else:
        try:
            response = ollama.chat(
                model=LLM,
                messages=[{"role": "user", "content":
                    "Answer only from this context. If evidence is missing, say insufficient evidence.\n"
                    f"Context: {context}\nQuestion: {q}"}],
                options={"temperature": 0.1, "num_predict": 120},
            )
            answer = response["message"]["content"].strip()
        except Exception:
            answer = "OLLAMA NOT AVAILABLE"
    results.append([q, context, answer, ""])
    print(f"\nQ: {q}\nA: {answer}")

with open("hallucination_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["question", "context", "answer", "hallucinated"])
    w.writerows(results)

reviewed = hallucinated = 0
if os.path.exists("hallucination_labels.csv"):
    for r in read_csv("hallucination_labels.csv"):
        label = r["hallucinated"].strip().lower()
        if label in ("yes", "no"):
            reviewed += 1
            hallucinated += label == "yes"

print("\n===== HALLUCINATION REPORT =====")
if reviewed:
    print(f"Reviewed: {reviewed}, Hallucinated: {hallucinated}, Rate: {hallucinated/reviewed:.2%}")
else:
    print("Not measured yet. Read hallucination_results.csv, then create")
    print("hallucination_labels.csv with columns: question,hallucinated (yes/no).")

print("\nEvaluation complete.")