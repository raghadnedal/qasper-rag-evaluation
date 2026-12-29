"""Prepare the pinned QASPER corpus. Run as documented in research/qasper."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

if __package__:
    from .inspect_qasper import BGE, DATA, SPLITS, reference
else:
    from inspect_qasper import BGE, DATA, SPLITS, reference

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/qasper/prepared"
REPORT = ROOT / "research/qasper/preparation.json"


def sources():
    paths = {s: hf_hub_download("allenai/qasper", f"qasper/{s}/0000.parquet",
             repo_type="dataset", revision=DATA, token=False) for s in SPLITS}
    ds = load_dataset("parquet", data_files=paths, cache_dir=str(ROOT / "data/qasper/cache"))
    tok = Tokenizer.from_file(hf_hub_download("BAAI/bge-small-en-v1.5",
                              "tokenizer.json", revision=BGE, token=False))
    tok.no_padding()
    tok.no_truncation()
    return ds, tok


def paragraphs(paper, split, tok):
    full = paper["full_text"]
    rows = []
    for s, (name, section) in enumerate(zip(full["section_name"], full["paragraphs"], strict=True)):
        for i, text in enumerate(section):
            rows.append(dict(split=split, paper_id=paper["id"], section_name=name,
                             section_index=s, paragraph_index=i, text=text,
                             paragraph_id=f"{paper['id']}_{s}_{i}"))
    encoded = tok.encode_batch([r["text"] for r in rows], add_special_tokens=False)
    for row, encoding in zip(rows, encoded, strict=True):
        n = len(encoding.ids)
        row.update(content_tokens=n, indexable=n > 0, needs_split=n > 510)
    return rows


def normalize(text):
    return " ".join(text.split())


class EvidenceIndex:
    """One paper only. Lists retain duplicate locations in source order."""
    def __init__(self, rows, headings):
        self.exact = defaultdict(list)
        self.normal = defaultdict(list)
        self.headings = set(headings)
        self.usable = set()
        for r in rows:
            pid = r["paragraph_id"]
            self.exact[r["text"]].append(pid)
            self.normal[normalize(r["text"])].append(pid)
            if r["indexable"]:
                self.usable.add(pid)

    def match(self, text):
        ids, method, category = [], None, "unmatched"
        if text.startswith("FLOAT SELECTED:"):
            label = text.split(":", 1)[1].strip().lower()
            if label.startswith("table"):
                category = "table"
            elif label.startswith("fig"):
                category = "figure"
        elif text in self.exact:
            ids, method = self.exact[text], "exact"
        elif text in self.headings:
            category = "heading"
        elif normalize(text) in self.normal:
            ids, method = self.normal[normalize(text)], "whitespace"
        if ids:
            category = "paragraph" if len(ids) == 1 else "ambiguous"
        return dict(text=text, category=category, method=method, paragraph_ids=ids,
                    usable=len(ids) == 1 and ids[0] in self.usable)


def classify(annotations):
    if not annotations:
        return "missing", "no_annotations"
    n = sum(a["original"]["unanswerable"] for a in annotations)
    if n == len(annotations):
        return "unanswerable", "unanswerable"
    if n:
        return "mixed", "mixed"
    if any(a["complete"] for a in annotations):
        return "answerable", "eligible"
    return "answerable", "no_complete_evidence"


def questions(paper, split, index):
    qas = paper["qas"]
    for qid, text, group in zip(qas["question_id"], qas["question"], qas["answers"], strict=True):
        annotations = []
        for aid, worker, a in zip(group["annotation_id"], group["worker_id"],
                                  group["answer"], strict=True):
            kind, value = reference(a)
            mapped = [index.match(e) for e in a["evidence"]]
            complete = (kind not in ("empty", "unanswerable") and bool(mapped)
                        and all(e["usable"] for e in mapped))
            annotations.append(dict(annotation_id=aid, worker_id=worker, original=a,
                                    answer_type=kind, reference_answer=value,
                                    evidence=mapped, complete=complete))
        status, reason = classify(annotations)
        yield dict(split=split, paper_id=paper["id"], question_id=qid, question=text,
                   answerability=status, eligibility=reason, primary_eligible=reason == "eligible",
                   annotations=annotations)


def summarize(q, counts, examples):
    counts[q["eligibility"]] += 1
    counts["questions"] += 1
    counts["multiple_annotations"] += len(q["annotations"]) > 1
    for a in q["annotations"]:
        counts["annotations"] += 1
        counts["complete_annotations"] += a["complete"]
        for e in a["evidence"]:
            counts["evidence"] += 1
            counts[e["category"]] += 1
            counts["whitespace"] += e["method"] == "whitespace"
            if q["split"] == "train":
                key = e["method"] if e["category"] == "paragraph" else e["category"]
                examples.setdefault(key, dict(question=q["question"], question_id=q["question_id"],
                    paper_id=q["paper_id"], eligibility=q["eligibility"], annotation_id=a["annotation_id"],
                    reference=a["reference_answer"], evidence=e))


def prepare(ds, tok):
    report = dict(dataset_revision=DATA, tokenizer_revision=BGE, splits={}, examples={})
    OUT.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        counts = Counter(unmatched=0)
        with (OUT / f"{split}.paragraphs.jsonl").open("w", encoding="utf8") as pf, \
             (OUT / f"{split}.questions.jsonl").open("w", encoding="utf8") as qf:
            for paper in ds[split]:
                counts["papers"] += 1
                rows = paragraphs(paper, split, tok)
                for r in rows:
                    counts["paragraphs"] += 1
                    counts["empty"] += not r["indexable"]
                    counts["oversized"] += r["needs_split"]
                    print(json.dumps(r, ensure_ascii=False), file=pf)
                index = EvidenceIndex(rows, paper["full_text"]["section_name"])
                for q in questions(paper, split, index):
                    summarize(q, counts, report["examples"])
                    print(json.dumps(q, ensure_ascii=False), file=qf)
        report["splits"][split] = counts
    return report


def check(ok, label):
    if not ok:
        raise ValueError(label)


def validate(ds):
    """Read JSONL back against source order, independently resolving each evidence item."""
    seen_papers, seen_questions, seen_paragraphs = set(), set(), set()
    hashes = {}
    for split in SPLITS:
        paths = [OUT / f"{split}.{kind}.jsonl" for kind in ("paragraphs", "questions")]
        with paths[0].open(encoding="utf8") as pf, paths[1].open(encoding="utf8") as qf:
            for p in ds[split]:
                pid, full, qas = p["id"], p["full_text"], p["qas"]
                check(pid not in seen_papers, f"duplicate or overlapping paper {pid}")
                seen_papers.add(pid)
                body = {}
                for s, section in enumerate(full["paragraphs"]):
                    for i, text in enumerate(section):
                        r = json.loads(next(pf))
                        key = f"{pid}_{s}_{i}"
                        check(key not in seen_paragraphs and r["paragraph_id"] == key, key)
                        seen_paragraphs.add(key)
                        check((r["paper_id"], r["split"], r["section_index"], r["paragraph_index"],
                               r["section_name"], r["text"]) ==
                              (pid, split, s, i, full["section_name"][s], text), key)
                        check(r["indexable"] == (r["content_tokens"] > 0) and
                              r["needs_split"] == (r["content_tokens"] > 510), key)
                        body[key] = r
                for j, qid in enumerate(qas["question_id"]):
                    q = json.loads(next(qf))
                    check(qid not in seen_questions and q["question_id"] == qid, qid)
                    seen_questions.add(qid)
                    check((q["paper_id"], q["split"], q["question"]) ==
                          (pid, split, qas["question"][j]), qid)
                    group = qas["answers"][j]
                    for k, (a, raw) in enumerate(zip(q["annotations"], group["answer"], strict=True)):
                        check(a["original"] == raw and a["annotation_id"] == group["annotation_id"][k]
                              and a["worker_id"] == group["worker_id"][k], qid)
                        if raw["yes_no"] is not None:
                            check(a["answer_type"] == "yes_no" and
                                  a["reference_answer"] is raw["yes_no"], qid)
                        valid = not raw["unanswerable"] and bool(raw["evidence"])
                        for e, text in zip(a["evidence"], raw["evidence"], strict=True):
                            ids = [x for x, r in body.items() if r["text"] == text]
                            if not ids and text not in full["section_name"] and not text.startswith("FLOAT SELECTED:"):
                                ids = [x for x, r in body.items() if normalize(r["text"]) == normalize(text)]
                            usable = len(ids) == 1 and body[ids[0]]["indexable"]
                            check(e["text"] == text and e["paragraph_ids"] == ids and e["usable"] == usable, qid)
                            valid &= usable
                        check(a["complete"] == valid, qid)
                    expected = (not any(a["unanswerable"] for a in group["answer"])
                                and any(a["complete"] for a in q["annotations"]))
                    check(q["primary_eligible"] == expected, qid)
            check(not pf.read() and not qf.read(), split)
        for path in paths:
            with path.open("rb") as f:
                hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(result="PASS", unique_papers=len(seen_papers), unique_questions=len(seen_questions),
                unique_paragraphs=len(seen_paragraphs), sha256=hashes)


def main():
    ds, tok = sources()
    report = prepare(ds, tok)
    report["validation"] = validate(ds)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(REPORT)


if __name__ == "__main__":
    main()
