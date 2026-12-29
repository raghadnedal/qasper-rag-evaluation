"""Run with python3 src/evaluation/inspect_qasper.py > report.json.
Tested with datasets 5.0.1 and tokenizers 0.22.2. Only tokenizer JSON is needed.
"""
import json
from collections import Counter, defaultdict
from math import ceil
from statistics import mean, median

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DATA = "06806e4608976fc2fac0a090ac425d5b2b29caf4"  # refs/convert/parquet
BGE = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
SPLITS = ("train", "validation", "test")


def reference(a):
    if a["unanswerable"]:
        return "unanswerable", None
    if a["yes_no"] is not None:
        return "yes_no", a["yes_no"]
    if a["extractive_spans"]:
        return "extractive", a["extractive_spans"]
    if a["free_form_answer"]:
        return "free_form", a["free_form_answer"]
    return "empty", None


def locate(text, index, paper):
    if text.startswith("FLOAT SELECTED:"):
        caption = text.split(":", 1)[1].strip()
        kind = "table" if caption.lower().startswith("table") else (
            "figure" if caption.lower().startswith("fig") else "other_float")
        return kind, []
    if text in index:
        return ("exact" if len(index[text]) == 1 else "ambiguous"), index[text]
    if text in paper["full_text"]["section_name"]:
        return "heading", []
    if text == paper["abstract"]:
        return "abstract", []
    if text == paper["title"]:
        return "title", []
    if text in paper["figures_and_tables"]["caption"]:
        return "caption", []
    return "unmatched", []


def inspect(papers, tokenizer, examples):
    counts, types, matches = Counter(), Counter(), Counter()
    lengths, sizes = [], []
    for paper in papers:
        full = paper["full_text"]
        index = defaultdict(list)
        paragraphs = []
        for s, section in enumerate(full["paragraphs"]):
            for i, text in enumerate(section):
                index[text].append((s, i))
                paragraphs.append(text)
        normalized = defaultdict(list)
        for text, positions in index.items():
            normalized[" ".join(text.split())].extend(positions)
        sizes.append(len(paragraphs))
        lengths.extend(len(enc.ids) for enc in tokenizer.encode_batch(
            paragraphs, add_special_tokens=False))

        qas = paper["qas"]
        for qid, question, group in zip(qas["question_id"], qas["question"],
                                        qas["answers"], strict=True):
            answers = group["answer"]
            counts["questions"] += 1
            counts["multiple"] += len(answers) > 1
            n = sum(a["unanswerable"] for a in answers)
            counts["all_unanswerable"] += 0 < n == len(answers)
            counts["mixed"] += 0 < n < len(answers)
            has_float = has_body = resolved = False
            for aid, a in zip(group["annotation_id"], answers, strict=True):
                kind, value = reference(a)
                types[kind] += 1
                for text in a["evidence"]:
                    category, locations = locate(text, index, paper)
                    if category == "unmatched":
                        candidates = normalized.get(" ".join(text.split()), [])
                        if candidates:
                            category = "whitespace" if len(candidates) == 1 else "whitespace_ambiguous"
                    resolved |= category in ("exact", "whitespace")
                    matches[category] += 1
                    has_float |= text.startswith("FLOAT SELECTED:")
                    has_body |= bool(locations)
                    if (examples is not None and kind not in examples
                            and kind in ("extractive", "yes_no", "free_form")
                            and len(answers) == len(a["evidence"]) == 1
                            and category == "exact" and 120 <= len(text) <= 500):
                        s, i = locations[0]
                        examples[kind] = dict(paper=paper["id"], question_id=qid,
                            question=question, annotation=aid, answer=value,
                            evidence=text, section=full["section_name"][s],
                            position=[s, i], paragraph=full["paragraphs"][s][i])
            counts["answerable_vote_no_unique_after_normalization"] += n < len(answers) and not resolved
            counts["with_float"] += has_float
            counts["no_body_match"] += not has_body
            counts["answerable_vote_no_body"] += n < len(answers) and not has_body

    lengths.sort()
    return dict(papers=len(sizes), **counts, annotations=sum(types.values()),
                types=types, evidence=sum(matches.values()), matches=matches,
                paragraphs=len(lengths), per_paper=round(mean(sizes), 2),
                tokens=dict(mean=round(mean(lengths), 2), median=median(lengths),
                            p95=lengths[ceil(.95 * len(lengths)) - 1],
                            max=max(lengths), empty=lengths.count(0),
                            over_510=sum(x > 510 for x in lengths)))


def main():
    # Resolve immutable files directly to avoid executing the legacy dataset script.
    files = {s: hf_hub_download("allenai/qasper", f"qasper/{s}/0000.parquet",
             repo_type="dataset", revision=DATA, token=False) for s in SPLITS}
    ds = load_dataset("parquet", data_files=files)
    tok = Tokenizer.from_file(hf_hub_download("BAAI/bge-small-en-v1.5",
                              "tokenizer.json", revision=BGE, token=False))
    tok.no_truncation()
    tok.no_padding()
    examples = {}
    stats = {s: inspect(ds[s], tok, examples if s == "train" else None) for s in SPLITS}
    print(json.dumps(dict(dataset_revision=DATA, tokenizer_revision=BGE,
        schema=ds["train"].features.to_dict(), splits=stats, examples=examples),
        indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
