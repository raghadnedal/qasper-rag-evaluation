"""Offline audit and paired inference on the complete frozen panel."""
import hashlib
import json
import math
import re
import string
from collections import Counter, defaultdict
from statistics import mean

from src.evaluation.qasper_heldout import FREEZE, OUT, Ledger, config, jobs, p, g


class MissingJudge(Exception):
    """All permitted attempts exhausted. Support remains unknown."""


def independent(answer, refs):
    def words(text):
        t = "".join(ch for ch in text.lower() if ch not in string.punctuation)
        return re.sub(r"\b(?:an|the|a)\b"," ",t).split()
    pred = words(answer)
    f1 = em = 0
    for ref in refs:
        target = words(ref)
        common = sum(min(n,target.count(w)) for w,n in Counter(pred).items())
        if common:
            prec, rec = common/len(pred), common/len(target)
            f1 = max(f1,2*prec*rec/(prec+rec))
        em = max(em,int(pred==target))
    return f1,em


def replay(items, ledger, config_templates):
    by_key = defaultdict(list)
    for event in ledger.events:
        by_key[event["key"]].append(event)
    seen = set()
    rows = []
    for j in items:
        public = dict(question=j["question"],sources=j["sources"])
        def call(key, body, validate=None):
            seen.add(key)
            template = config_templates["judge" if validate else "generator"]
            expected = json.loads(json.dumps(template))
            expected["messages"][1]["content"] = json.dumps(public,ensure_ascii=False)
            g.require(body==expected, "unexpected model input")
            fingerprint = hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
            events = by_key[key]
            g.require(1<=len(events)<=3 and all(e["hash"]==fingerprint for e in events),"attempts")
            if validate and not (OUT/(key+".json")).exists():
                g.require(len(events)==3,"unfinished judge")
                for attempt in events:
                    if attempt.get("finish")=="stop" and isinstance(attempt.get("text"),str):
                        try:
                            validate(attempt["text"])
                        except (ValueError,TypeError):
                            continue
                        raise ValueError("valid judgment without cache")
                raise MissingJudge
            event = ledger.call(key,body,validate)
            g.require(event in events and event["model"] in (body["model"],g.CANONICAL[body["model"]]),
                      "cache/journal disagreement")
            if not validate:
                public["answer"] = event["text"] or ""
            return event
        try:
            row = p.evaluate(j,call)
            row["judge_failed"] = False
        except MissingJudge:
            gen = by_key[j["question_id"]+"_"+j["method"]+"_gen"][-1]
            answer = gen["text"]
            clean, abstain, markers, valid = g.parse(answer,j["sources"])
            g.require(not abstain and gen["finish"]=="stop","invalid generation")
            f1, em = g.scores(clean,j["references"])
            row = dict(**j, answer=answer, verdict=None, abstain=False, malformed=False,
                       grounded=None, correctness=None, judge_failed=True,
                       validity=len(valid)/max(1,len(markers)),f1=f1,em=em,
                       latency=gen["seconds"],input_tokens=gen["usage"]["prompt_tokens"],
                       output_tokens=gen["usage"]["completion_tokens"],cost=gen["usage"]["cost"])
        clean = re.sub(r"\[\s*[sS]\s*\d+[^\]\n]*\]", " ", row["answer"])
        f,em = (0,0) if row["malformed"] or row["abstain"] else independent(clean,j["references"])
        g.require(math.isclose(row["f1"],f) and em==row["em"], "score disagreement")
        rows.append(row)
    g.require(seen==set(by_key), "unexpected requests")
    return rows


def verify_retrieval(rows):
    lookup = {(r["question_id"],r["method"]):r for r in rows}
    checked = 0
    for folder in ("test","exploratory_dense_rerank/test"):
        with (g.DATA/"retrieval"/folder/"results.jsonl").open() as f:
            for rec in map(json.loads,f):
                for m,v in rec["methods"].items():
                    row = lookup[rec["question_id"],m]
                    g.require([s["paragraph_id"] for s in row["mapping"].values()]==v["ranking"][:5]
                              and math.isclose(row["retrieved"],v["best"]["Recall@5"])
                              and row["supplied"]<=row["retrieved"],"ranking or coverage")
                    checked += 1
    g.require(checked==5470,"coverage")


def summarize(rows, ledger):
    # Zero is used only for the lower bound. Preserve nulls in the records.
    lower = [dict(r,grounded=0,correctness=0) if r["judge_failed"] else r for r in rows]
    out = p.summarize(lower,ledger.events)
    for m,metrics in out["metrics"].items():
        panel = [r for r in rows if r["method"]==m]
        for name in ("f1","em","validity","correctness","grounded","abstain","retrieved","supplied"):
            g.require(math.isclose(metrics[name],sum(r[name] for r in lower if r["method"]==m)/1094),"aggregate")
        missing = [r for r in panel if r["judge_failed"]]
        n = len(missing)
        metrics.update(judge_failed=n,judged=metrics["answered"],answered=metrics["answered"]+n)
        for k in ("grounded","correctness"):
            upper = n if k=="grounded" else sum(r["validity"] for r in missing)
            observed = sum(r[k] for r in panel if not r["judge_failed"])
            metrics[k+"_observed"] = observed/(1094-n)
            metrics[k+"_answered_observed"] = metrics.pop(k+"_answered")
            metrics.pop(k)
            for key,den in [(k,1094),(k+"_answered",metrics["answered"])]:
                metrics[key+"_bounds"] = [observed/den,(observed+upper)/den] if den else None
        metrics.update(malformed_rate=metrics["malformed"]/1094,
                       latency_p95=float(p.np.percentile([r["latency"] for r in panel],95)))
        for subset in ("full","other"):
            values = [r["f1"] for r in panel if (r["supplied"]==1)==(subset=="full")]
            metrics[subset] = dict(n=len(values),f1=mean(values) if values else None)
    runs = [json.loads(path.read_text()) for path in sorted(OUT.glob("run-*.json"))]
    g.require(runs and all(r["config"]==g.sha(FREEZE) for r in runs),"run configuration")
    out.update(bootstrap=p.bootstrap(rows),sensitivity=p.bootstrap(rows,True),
               conflicts=sum(r["conflict"] for r in rows)//5,papers=len({r["paper_id"] for r in rows}),
               runtime=sum(r["end"]-r["start"] for r in runs),
               failures=[item for r in runs for item in r["failures"]],
               statuses=dict(Counter(str(e.get("status",e.get("error"))) for e in ledger.events)),
               reserved_or_spent=str(ledger.spent),config_sha256=g.sha(FREEZE),
               journal_sha256=g.sha(ledger.path))
    return out


def main():
    config_templates = config()
    ledger = Ledger(OUT/"requests.jsonl",None)
    g.require(not ledger.pending,"unsettled requests")
    rows = replay(jobs(config_templates),ledger,config_templates)
    verify_retrieval(rows)
    tmp = OUT/"results.tmp"
    with tmp.open("w") as f:
        for r in rows:
            print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=f)
    with tmp.open() as f:
        saved = list(map(json.loads,f))
    g.require(saved==rows,"serialization")
    summary = summarize(saved,ledger)
    summary["results_sha256"] = g.sha(tmp)
    if (OUT/"summary.json").exists():
        g.require(json.loads((OUT/"summary.json").read_text())==summary and
                  g.sha(OUT/"results.jsonl")==g.sha(tmp),"replay mismatch")
        tmp.unlink()
    else:
        tmp.replace(OUT/"results.jsonl")
        g.write(OUT/"summary.json",summary)
    print("verified",len(rows),summary["results_sha256"])


if __name__=="__main__":
    main()
