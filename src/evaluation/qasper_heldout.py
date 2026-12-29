"""Phase 6 held-out execution. Default is offline replay."""
import argparse
import fcntl
import hashlib
import json
import os
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import httpx

from src.evaluation import qasper_protocol as p

g = p.g
OUT = g.DATA / "generation/test"
FREEZE = p.SPEC.with_name("phase6_frozen.json")
DIGEST = "137ea944c612e22f5813671cb757fd406ee9b536d5ad948847c3954b0e76de6a"
CAP = Decimal("4")
ESTIMATE = Decimal("3.57")


def config():
    spec = json.loads(FREEZE.read_text())
    approved = json.loads(json.dumps(p.proposal()))
    approved["status"] = "frozen"
    g.require(g.sha(p.SPEC) == DIGEST and spec == approved, "configuration drift")
    return spec


def jobs(spec):
    def read(name, sha):
        path = g.DATA / name
        g.require(g.sha(path) == sha, name)
        with path.open() as stream:
            for r in map(json.loads, stream):
                g.require(r["split"] == "test", "wrong split")
                yield r
    def prepared(kind):
        name = f"test.{kind}.jsonl"
        return read("prepared/"+name, spec["prepared_sha256"][name])
    paragraphs = {r["paragraph_id"]:r for r in prepared("paragraphs") if r["indexable"]}
    texts = {k:v["text"] for k,v in paragraphs.items()}
    questions = [q for q in prepared("questions") if q["primary_eligible"]]
    qs = {q["question_id"]:q for q in questions}
    g.require(len(qs)==len(questions)==1094, "eligibility")
    tok = g.Tokenizer.from_file(g.hf_hub_download("BAAI/bge-small-en-v1.5", "tokenizer.json",
        revision=spec["context"]["revision"], local_files_only=True))
    tok.no_padding()
    tok.no_truncation()
    panel = {}
    for folder, sha in zip(("test","exploratory_dense_rerank/test"),spec["source_results_sha256"]):
        for row in read("retrieval/"+folder+"/results.jsonl",sha):
            qid = row["question_id"]
            q = qs[qid]
            g.require(q["paper_id"] == row["paper_id"], "wrong paper")
            for m, data in row["methods"].items():
                ids = data["ranking"][:5]
                g.require(len(set(ids))==5 and (qid,m) not in panel, "invalid panel")
                mapping, sources = g.evidence(ids,texts,tok)
                j = dict(question_id=qid, paper_id=q["paper_id"], method=m,
                         question=q["question"], sources=sources, mapping=mapping,
                         references=[g.reference(a) for a in q["annotations"]])
                panel[qid,m] = p.annotate(j,q,paragraphs)
    g.require(set(panel)=={(i,m) for i in qs for m in g.METHODS}, "coverage")
    result = [panel[k] for k in sorted(panel)]
    random.Random(g.SEED).shuffle(result)
    return result


def bound(body):
    # One token per serialized UTF-8 byte plus ample framing/schema allowance.
    a,b = g.PRICES[body["model"]]
    return (Decimal(len(json.dumps(body).encode())+4096)*Decimal(str(a))
            + Decimal(body["max_tokens"])*Decimal(str(b)))/1000000


class Ledger:
    def __init__(self, path, client):
        self.path, self.client = path, client
        self.lock = threading.Lock()
        self.local = threading.local()
        self.events = []
        self.pending = {}
        self.spent = Decimal(0)
        self.attempts = Counter()
        self.stopped = False
        if path.exists():
            with path.open() as f:
                for line in f:
                    self.apply(json.loads(line))

    def apply(self, e):
        if "reserve" in e:
            self.pending[e["key"]] = Decimal(e["reserve"])
            self.attempts[e["key"]] += 1
            return
        self.events.append(e)
        hold = self.pending.pop(e["key"])
        cost = (e.get("usage") or {}).get("cost")
        if cost is None:
            self.spent += hold
        else:
            self.spent += Decimal(str(cost))
            g.require(0 <= Decimal(str(cost)) <= hold, "cost outside reservation")

    def append(self, event):
        with self.path.open("a") as f:
            print(json.dumps(event),file=f)
            f.flush()
            os.fsync(f.fileno())
        self.apply(event)

    def post(self, url, json):
        key = self.local.key
        with self.lock:
            amount = bound(json)
            g.require(not self.stopped and key not in self.pending and self.attempts[key]<3,
                      "request blocked")
            if self.spent + sum(self.pending.values()) + amount > CAP:
                self.stopped = True
                raise RuntimeError("cap")
            self.append(dict(key=key,reserve=str(amount),timestamp=time.time()))
        return self.client.post(url,json=json)

    def log(self,e):
        with self.lock:
            self.append(e)
            if len(self.events)%200==0:
                print(len(self.events), "attempts, reserved or charged",self.spent,flush=True)

    def call(self,key,body,validate=None):
        self.local.key = key
        cache = OUT/(key+".json")
        if not cache.exists():
            if key.endswith("_v2_judge") and self.attempts[key]==3:
                raise ValueError("judge validation failed")
            g.require(self.client is not None, "missing cache")
        result = g.request(self,key,body,self.log,validate,cache_dir=OUT)
        if validate:
            validate(result["text"])
        return result


def check(client):
    catalog = {r["id"]:r for r in client.get(g.URL+"models").raise_for_status().json()["data"]}
    for m, prices in g.PRICES.items():
        r = catalog[m]
        g.require(r["canonical_slug"]==g.CANONICAL[m] and all(
            Decimal(r["pricing"][k])*1000000==Decimal(str(v))
            for k,v in zip(("prompt","completion"),prices)), "price or model drift")
    key = os.getenv("OPENROUTER_API_KEY") or g.dotenv_values(g.ROOT/".env").get("OPENROUTER_API_KEY")
    g.require(bool(key),"credentials")
    client.headers["Authorization"]="Bearer "+key
    def info(route):
        return client.get(g.URL+route).raise_for_status().json()["data"]
    credit = info("credits")
    remaining = info("key")["limit_remaining"]
    return min(credit["total_credits"]-credit["total_usage"],remaining if remaining is not None else 1e9)


def execute(items):
    if (OUT/"summary.json").exists():
        print("Completed run. Use the offline replay for verification.")
        return
    with httpx.Client(timeout=60) as client:
        ledger = Ledger(OUT/"requests.jsonl",client)
        balance = check(client)
        g.require(ESTIMATE<=CAP and balance>=float(CAP-ledger.spent) and not ledger.pending,
                  "budget or unresolved reservations")
        start = time.time()
        failures = []
        def work(j):
            if ledger.stopped:
                return
            try:
                p.evaluate(j,ledger.call)
            except Exception as exc:
                name = j["question_id"]+"_"+j["method"]
                failures.append((name,type(exc).__name__))
                if not (isinstance(exc,ValueError) and str(exc)=="judge validation failed"):
                    ledger.stopped=True
                print("failure",name,type(exc).__name__,flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(work,items))
        g.write(OUT/f"run-{start}.json",dict(start=start,end=time.time(),failures=failures,
                stopped=ledger.stopped,spent_or_reserved=str(ledger.spent),config=g.sha(FREEZE)))
        print("failures",len(failures),"spent or reserved",ledger.spent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute",action="store_true")
    args = parser.parse_args()
    spec = config()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        items = jobs(spec)
        print(len(items),"validated",g.sha(FREEZE),flush=True)
        if args.execute:
            execute(items)
