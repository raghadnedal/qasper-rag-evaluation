"""Post hoc release analyses. No models, network, database or experiment runners."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]/"data/qasper"
Q = HERE.parent/"qasper"
OUT = HERE/"supplement"
METHODS = ("bm25","dense","hybrid","rerank","dense_rerank")
MARK = re.compile(r"\[\s*[Ss]\s*\d+[^\]\n]*\]")


def read(path,digest):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Unexpected input {path.name}")
    with path.open() as stream:
        yield from map(json.loads,stream)


def polarity(answer):
    clean = MARK.sub(" ",answer).strip()
    match = re.match(r"^(yes|no)\b",clean,re.I)
    return match.group(1).lower() if match else None


def interval(rows, key):
    # Preserve first-seen paper order separately in the two archived files.
    groups = defaultdict(list)
    for r in rows:
        groups[r["paper_id"]].append(key(r))
    assert len(groups)==393 and len(rows)==1094
    total = np.array([sum(x) for x in groups.values()])
    n = np.array([len(x) for x in groups.values()])
    rng = np.random.default_rng(20261223)
    replicates = []
    for _ in range(100):
        p = rng.integers(len(n), size=(100,len(n)))
        replicates.extend(total[p].sum(1)/n[p].sum(1))
    return [total.sum()/n.sum(),*np.percentile(replicates,[2.5,97.5])]


def write(name,columns,values):
    with (OUT/(name+".csv")).open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(values)


def main():
    OUT.mkdir(exist_ok=True)
    spec=json.loads((Q/"phase6_frozen.json").read_text())
    test=list(read(DATA/"retrieval/test/results.jsonl",spec["source_results_sha256"][0]))
    gen=list(read(DATA/"generation/test/results.jsonl",
        "e83525d68cadf3b31497c43712b9d555f004307e1855b77d456e8c4a9753714e"))
    extra=list(read(DATA/"retrieval/exploratory_dense_rerank/test/results.jsonl",
                    spec["source_results_sha256"][1]))
    latency=[]
    for m in METHODS:
        ts=[r["methods"][m]["estimated_total_ms" if m=="dense_rerank" else "ms"]
            for r in (extra if m=="dense_rerank" else test)]
        assert len(ts)==1094
        latency.append([m,len(ts),statistics.mean(ts),statistics.median(ts),np.percentile(ts,95)])
    write("latency","method n mean_ms median_ms p95_ms",latency)
    refs={}
    for q in read(DATA/"prepared/test.questions.jsonl",spec["prepared_sha256"]["test.questions.jsonl"]):
        if q["primary_eligible"] and all(a["answer_type"]=="yes_no" for a in q["annotations"]):
            refs[q["question_id"]]={"yes" if a["reference_answer"] else "no" for a in q["annotations"]}
    assert len(refs)==142 and Counter(map(len,refs.values()))=={1:107,2:35}
    panel=defaultdict(dict)
    for r in gen:
        panel[r["question_id"]][r["method"]]=r
    assert len(gen)==5470 and len(panel)==1094 and all(set(x)==set(METHODS) for x in panel.values())
    for r in test:
        for m in METHODS[:4]:
            assert r["methods"][m]["best"]["Recall@5"]==panel[r["question_id"]][m]["retrieved"]
    boolean,validity,coverage=[],[],[]
    for m in METHODS:
        rows=[d[m] for d in panel.values()]
        counts=Counter()
        for i,votes in refs.items():
            if len(votes)>1:
                continue
            r=panel[i][m]
            pred=polarity(r["answer"])
            gold=next(iter(votes))
            counts[gold]+=1
            result="abstain" if r["abstain"] else "unparsed" if not pred else (
                "correct" if pred==gold else "opposite")
            counts[result]+=1
            counts[gold+"_correct"]+=result=="correct"
        boolean.append([m,107,35,*[counts[k] for k in
            ("yes","yes_correct","no","no_correct","opposite","abstain","unparsed")],
            counts["correct"]/107])
        ans=[r for r in rows if not r["abstain"] and not r["malformed"]]
        validity.append([m,len(ans),statistics.mean(r["validity"] for r in rows),
            statistics.mean(r["validity"] for r in ans),sum(r["validity"]<1 for r in ans)])
        for stage in ("retrieved","supplied"):
            for label,cond in [("none",lambda a:a==0),("partial",lambda a:0<a<1),("full",lambda a:a==1)]:
                subset=[r for r in rows if cond(r[stage])]
                coverage.append([m,stage,label,len(subset),statistics.mean(r["f1"] for r in subset),
                                 statistics.mean(r["abstain"] for r in subset)])
    write("boolean","method eligible conflicting yes yes_correct no no_correct opposite abstain unparsed accuracy",boolean)
    write("citations","method answered all_validity answered_validity below_one",validity)
    write("coverage","method stage level n f1 abstain",coverage)
    def recall(r):
        return r["methods"]["rerank"]["best"]["Recall@5"]-r["methods"]["dense"]["best"]["Recall@5"]
    write("posthoc","metric hr_minus_dense lower upper",[
        ["Recall@5",*interval(test,recall)],
        ["F1",*interval([dict(d,paper_id=d["dense"]["paper_id"]) for d in panel.values()],lambda d:d["rerank"]["f1"]-d["dense"]["f1"])]
    ])
    changes=[]
    for sign in (1,0,-1):
        delta=[d["rerank"]["f1"]-d["hybrid"]["f1"] for d in panel.values()
               if np.sign(d["rerank"]["supplied"]-d["hybrid"]["supplied"])==sign]
        changes.append([sign,len(delta),sum(x>0 for x in delta),delta.count(0),
                        sum(x<0 for x in delta),statistics.mean(delta)])
    write("changes","coverage_sign n wins ties losses mean_change",changes)


if __name__=="__main__":
    main()
