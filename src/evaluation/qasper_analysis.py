"""Offline Phase 7. Only reads frozen test results and prepared answer types."""
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/qasper"
DEST = ROOT / "research/qasper"
OUT = DEST / "phase7"
METHODS = ["bm25","dense","hybrid","rerank","dense_rerank"]
LABEL = ["BM25","Dense","Hybrid","Hybrid + R","Dense + R*"]
COLORS = ["#64748b","#0072B2","#009579","#25346D","#C14E12"]
TYPES = ["extractive","free_form","yes_no","mixed"]


def read(path):
    return json.loads(path.read_text())


def records(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(path)
    with path.open() as f:
        yield from map(json.loads,f)


def load():
    frozen = read(DEST/"phase6_frozen.json")
    gen = DATA/"generation/test"
    summary = read(gen/"summary.json")
    assert summary["results_sha256"]=="e83525d68cadf3b31497c43712b9d555f004307e1855b77d456e8c4a9753714e"
    types = {}
    name = "test.questions.jsonl"
    for q in records(DATA/"prepared"/name,frozen["prepared_sha256"][name]):
        if q["primary_eligible"]:
            values = {a["answer_type"] for a in q["annotations"]}
            types[q["question_id"]] = next(iter(values)) if len(values)==1 else "mixed"
    ranks = {}
    ci = {}
    for i,folder in enumerate(["test","exploratory_dense_rerank/test"]):
        base = DATA/"retrieval"/folder
        s = read(base/"summary.json")
        if i:
            ci.update({"dense_rerank-"+k:v for k,v in s["best"]["differences"].items()})
        else:
            ci.update(s["comparisons"]["best"])
        for rec in records(base/"results.jsonl",frozen["source_results_sha256"][i]):
            for m,v in rec["methods"].items():
                ranks[rec["question_id"],m] = v
    rows = []
    for r in records(gen/"results.jsonl",summary["results_sha256"]):
        q,m = r["question_id"],r["method"]
        v = ranks.pop((q,m))
        assert v["ranking"][:5]==[x["paragraph_id"] for x in r["mapping"].values()]
        assert np.isclose(r["retrieved"],v["best"]["Recall@5"])
        a,b = r["retrieved"],r["supplied"]
        assert 0<=b<=a<=1
        judged = bool(r["verdict"])
        rows.append(dict(q=q,method=m,kind=types[q],ms=v.get("ms",v.get("estimated_total_ms")),
            **v["best"],**{k:r[k] for k in ("retrieved","supplied","f1","em","abstain","validity",
            "grounded","correctness","judge_failed","conflict","latency","malformed")},
            output_tokens=r["output_tokens"],judged=judged,clipped=sum(x["truncated"] for x in r["mapping"].values()),
            loss=a>b,lost_full=a==1 and b<1,zero_full=b==1 and not r["abstain"] and r["f1"]==0,
            grounded_zero=judged and r["grounded"]==1 and r["f1"]==0,
            unsupported_exact=judged and r["grounded"]==0 and r["f1"]==1,
            invalid=not r["abstain"] and r["validity"]<1,
            citation_gap=judged and r["correctness"]<r["validity"],
            wrong_bool=b==1 and not r["conflict"] and types[q]=="yes_no" and r["f1"]==0
            and r["answer"].lower().split("[")[0].strip(" .") in ("yes","no")))
    assert not ranks and len(rows)==5470 and len(types)==1094
    df = pd.DataFrame(rows)
    assert df.groupby("q").method.nunique().eq(5).all()
    for m,d in df.groupby("method"):
        for k in ("f1","supplied","retrieved","abstain"):
            assert np.isclose(d[k].mean(),summary["metrics"][m][k])
    return df,ci,summary


def table(name,df):
    df.to_csv(OUT/(name+".csv"),float_format="%.10g")


def analyze(d,ci,s):
    means = d.groupby("method").mean(numeric_only=True).loc[METHODS]
    table("methods",means)
    errors = ["loss","lost_full","zero_full","wrong_bool","grounded_zero","unsupported_exact",
              "invalid","citation_gap","abstain","judge_failed","judged","clipped"]
    table("errors",d.groupby("method")[errors].sum().loc[METHODS])
    table("judge_status",d[d.judged|d.judge_failed].groupby("judge_failed").agg(
        n=("q","size"),f1=("f1","mean"),output_tokens=("output_tokens","mean")))
    table("diagnostics",d.groupby(["unsupported_exact","conflict","loss","abstain"]).size().to_frame("n"))
    grouped = []
    for m,g in [*d.groupby("method"),("all",d)]:
        for stage in ("retrieved","supplied"):
            for level,subset in zip(["None","Partial","Full"],[g[g[stage]==0],
                    g[g[stage].between(0,1,inclusive="neither")],g[g[stage]==1]]):
                grouped.append(dict(method=m,stage=stage,level=level,n=len(subset),
                                    f1=subset.f1.mean(),abstain=subset.abstain.mean()))
    coverage = pd.DataFrame(grouped).set_index("method")
    table("coverage",coverage)
    types = d.groupby(["kind","method"]).agg(n=("q","size"),f1=("f1","mean"),
        em=("em","mean"),recall=("retrieved","mean"),abstain=("abstain","mean"))
    table("types",types)
    panel = d.set_index(["q","method"]).unstack()
    changes, intervals = [],[]
    for key,stats in ci.items():
        a,b = key.split("-")
        delta = lambda k: panel[k,a]-panel[k,b]
        for metric,dist,k in [("Recall@5",stats,"retrieved"),("F1",s["bootstrap"][key],"f1")]:
            assert np.isclose(delta(k).mean(),dist["delta"])
            intervals.append([key,metric,dist["delta"],*dist["ci95"]])
        for k in ("retrieved","supplied","f1"):
            for direction in (1,0,-1):
                ix = np.sign(delta(k))==direction
                f = delta("f1")[ix]
                changes.append([key,k,direction,len(f),sum(f>0),sum(f==0),sum(f<0),f.mean()])
    table("changes",pd.DataFrame(changes,columns="pair metric sign n wins ties losses mean_f1_change".split()).set_index("pair"))
    cis = pd.DataFrame(intervals,columns="pair metric delta lower upper".split()).set_index("pair")
    table("intervals",cis)
    bounds = []
    for m,g in d.groupby("method"):
        for k in ("grounded","correctness"):
            for suffix,z in [("",g),("_answered",g[g.judged|g.judge_failed])]:
                high = z.judge_failed.sum() if k=="grounded" else z[z.judge_failed].validity.sum()
                lo = z[k].sum()/len(z)
                hi = lo+high/len(z)
                assert np.allclose([lo,hi],s["metrics"][m][k+suffix+"_bounds"])
                bounds.append([m,k+suffix,len(z),z[k].mean(),lo,hi])
    table("bounds",pd.DataFrame(bounds,columns="method metric n observed lower upper".split()).set_index("method"))
    return means,coverage.loc["all"],types,cis


def figures(means,coverage,types,cis):
    mpl.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,
        "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#CBD5DF",
        "text.color":"#152942","axes.labelcolor":"#152942","xtick.color":"#354963",
        "ytick.color":"#354963","axes.axisbelow":True,"axes.titleweight":"bold",
        "axes.grid":True,"grid.color":"#E0E7EF","ytick.major.size":0})
    def save(fig,name):
        for ext in ("pdf","png"):
            fig.savefig(OUT/(name+"."+ext),dpi=450,bbox_inches="tight",
                        metadata={"CreationDate":None} if ext=="pdf" else {})
        plt.close(fig)
    y = np.arange(5)
    for metric,name,title,lim in [("retrieved","retrieval","Evidence recall at rank 5",80),
                                  ("f1","answers","Maximum-reference answer F1",45)]:
        fig,ax = plt.subplots(figsize=(6.6,3.1))
        ax.yaxis.grid(False)
        bars = ax.barh(y,100*means[metric],color=COLORS,height=.57)
        bars[-1].set_hatch("///")
        bars[-1].set_edgecolor("white")
        ax.bar_label(bars,fmt="%.2f",padding=5)
        ax.set(yticks=y,yticklabels=LABEL,xlim=(0,lim),xlabel="Percent")
        ax.invert_yaxis()
        ax.set_title(title,loc="left",pad=10)
        save(fig,name)
    fig,ax = plt.subplots(figsize=(7.5,4))
    ax.axvline(0,color="#718096",lw=1)
    ax.axhline(3.5,color="#718096",ls=":",lw=1)
    ax.yaxis.grid(False)
    for metric,c,dy,marker in [("Recall@5",COLORS[1],-.14,"o"),("F1",COLORS[2],.14,"s")]:
        z = cis[cis.metric==metric]
        ax.errorbar(z.delta*100,np.arange(6)+dy,xerr=np.array([z.delta-z.lower,z.upper-z.delta])*100,
                    color=c,fmt=marker,capsize=3,label=metric)
    names = dict(zip(METHODS,LABEL))
    ax.set(yticks=np.arange(6),yticklabels=[" − ".join(names[x] for x in k.split("-")) for k in z.index],
           xlabel="First minus second (percentage points)",ylim=(5.55,-.6))
    ax.legend(frameon=False,loc="lower right")
    ax.set_title("Paired differences and 95% intervals",loc="left",pad=10)
    save(fig,"intervals")
    fig,axes = plt.subplots(1,2,figsize=(7,3.3),layout="constrained")
    for ax,k,title in zip(axes,["f1","abstain"],["Answer F1 (%)","Abstention (%)"]):
        for i,stage in enumerate(("retrieved","supplied")):
            vals = coverage[coverage.stage==stage][k]*100
            b = ax.bar(np.arange(3)+.36*(i-.5),vals,.35,color=COLORS[1+i],label=stage.title())
            ax.bar_label(b,fmt="%.1f",fontsize=8,padding=2)
        ax.set(xticks=range(3),xticklabels=["None","Partial","Full"],ylim=(0,55 if k=="f1" else 30))
        ax.set_title(title,loc="left")
        ax.xaxis.grid(False)
    axes[0].legend(frameon=False,loc="upper left",fontsize=8)
    save(fig,"coverage")
    fig,ax = plt.subplots(figsize=(6.8,3.7))
    ax.set_xscale("log")
    for i,(x,r) in enumerate(zip(means.ms,100*means.retrieved)):
        ax.scatter(x,r,color=COLORS[i],marker="D" if i==4 else "o",s=135 if i==3 else 44)
        ax.annotate(LABEL[i],(x,r),xytext=[(9,2),(-36,7),(8,-9),(-80,-15),(-53,14)][i],
                    textcoords="offset points",arrowprops=dict(arrowstyle="-",color=COLORS[i]))
    ax.set(xlabel="Mean retrieval latency (ms, log scale)",ylabel="Recall@5 (%)",ylim=(41,74),xlim=(.1,510))
    ax.set_title("Retrieval quality and latency",loc="left")
    save(fig,"latency")
    fig,ax = plt.subplots(figsize=(7,3.4))
    ax.grid(False)
    a = types.f1.unstack().loc[TYPES,METHODS].to_numpy()*100
    im = ax.pcolormesh(y,np.arange(4),a,cmap="Blues",vmin=0,vmax=50,shading="nearest")
    ax.invert_yaxis()
    for (i,j),v in np.ndenumerate(a):
        ax.text(j,i,f"{v:.1f}",ha="center",va="center",color="white" if v>32 else "#0D2137")
    ax.set(xticks=y,xticklabels=LABEL,yticks=range(4),
           yticklabels=["Extractive (494)","Free form (66)","Yes/no (142)","Mixed (392)"])
    ax.set_title("Answer F1 by reference format (%)",loc="left",pad=10)
    fig.colorbar(im,ax=ax,shrink=.86).solids.set_rasterized(False)
    save(fig,"types")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    figures(*analyze(*load()))
