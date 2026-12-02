import os, re, csv, pathlib
from collections import defaultdict
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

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


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))

def acronyms_in(sentence):
    return [ac for ac in GLOSSARY if re.search(rf"\b{ac}\b", sentence)]

def expand(sentence, ac):
    scores = util.cos_sim(model.encode(sentence), SENSE_VEC[ac])[0]
    best = int(scores.argmax())
    return GLOSSARY[ac][best][0] if scores[best] >= EXPAND_THRESH else "UNSURE"


stats = defaultdict(lambda: [0, 0])
failures = []
civilian_total = civilian_wrong_defence = 0

for r in read_csv("data/test_set.csv"):
    ac, sentence, gold = r["acronym"].strip(), r["sentence"].strip(), r["correct_expansion"].strip()

    if ac == "NONE":
        predicted = "NONE" if not acronyms_in(sentence) else str(acronyms_in(sentence))
        gold = "NONE"
    else:
        predicted = expand(sentence, ac) if ac in acronyms_in(sentence) else "MISSED"

    stats[ac][1] += 1
    if predicted == gold:
        stats[ac][0] += 1
    else:
        failures.append((ac, gold, predicted, sentence))

    if r["gold_domain"].strip() == "civilian":
        civilian_total += 1
        if predicted == GLOSSARY[ac][0][0]:
            civilian_wrong_defence += 1

total = sum(t for _, t in stats.values())
correct = sum(c for c, _ in stats.values())


pdf = pathlib.Path("data/DAP2020.pdf")
text = re.sub(r"\s+", " ", " ".join(p.get_text() for p in pymupdf.open(pdf)))
doc_sents = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) > 6]
print(f"Encoding {len(doc_sents)} DAP sentences (one time)...")
doc_vecs = model.encode(doc_sents, batch_size=64, show_progress_bar=True)

refusal_ok = refusal_total = 0
for r in read_csv("data/refusal_test.csv"):
    best_match = util.cos_sim(model.encode(r["question"].strip()), doc_vecs)[0].max()
    refused = best_match < REFUSAL_THRESH
    should_answer = r.get("expected", "").strip() == "answer"
    refusal_total += 1
    refusal_ok += (refused != should_answer)


print("=" * 60)
print(f"Overall accuracy: {correct}/{total} = {correct/total:.1%}\n")
for ac, (c, t) in stats.items():
    print(f"  {ac:5s}: {c}/{t} = {c/t:.1%}")
if civilian_total:
    print(f"\nCivilian rows: {civilian_total}, wrongly given defence meaning: "
          f"{civilian_wrong_defence} ({civilian_wrong_defence/civilian_total:.1%})")
print(f"Refusal test: {refusal_ok}/{refusal_total} = {refusal_ok/refusal_total:.1%}")

print("\nFirst 10 failures:")
for ac, gold, pred, s in failures[:10]:
    print(f"  [{ac}] gold={gold!r} pred={pred!r} | {s[:80]}")

with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["metric", "value"])
    w.writerow(["overall_accuracy", f"{correct/total:.4f}"])
    for ac, (c, t) in stats.items():
        w.writerow([f"{ac}_acc", f"{c/t:.4f}"])
    if civilian_total:
        w.writerow(["civilian_fp_rate", f"{civilian_wrong_defence/civilian_total:.4f}"])
    w.writerow(["refusal_acc", f"{refusal_ok/refusal_total:.4f}"])

with open("failures.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["acronym", "gold", "predicted", "sentence"])
    w.writerows(failures)
print("\nwrote eval_results.csv and failures.csv")