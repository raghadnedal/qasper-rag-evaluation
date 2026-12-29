"""Release figure. Replot existing measurements on separate rows."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

path = Path(__file__).resolve().parent
with (path.parent/'qasper/phase7/methods.csv').open() as stream:
    data = {r["method"]:r for r in csv.DictReader(stream)}
mpl.rcParams.update({"pdf.fonttype":42,"font.size":10,"axes.edgecolor":"#b8c3cc",
                     "text.color":"#172d46","xtick.color":"#354963","ytick.color":"#354963"})
fig,(ax,bx)=plt.subplots(1,2,figsize=(8,2.9),layout="constrained")
names = ["bm25","dense","hybrid","rerank","dense_rerank"]
for j,(a,key,title,xlim) in enumerate([(ax,"ms","Mean retrieval time (ms, log scale)",(.1,2400)),
                                       (bx,"retrieved","Recall@5 (%)",(39,80))]):
    if not j:
        a.set_xscale("log")
    a.set_xlim(*xlim)
    for i,m in enumerate(names):
        color=["#64748b","#0072B2","#00836B","#25346D","#B34B12"][i]
        v=float(data[m][key])*(100 if j else 1)
        a.scatter(v,i,color=color,marker="D" if i==4 else "o",s=42)
        a.annotate(f"{v:.2f}" if j else f"{v:.3f}",(v,i),xytext=(7,0),textcoords="offset points",va="center")
    a.set(ylim=(4.55,-.55),yticks=range(5),yticklabels=["BM25","Dense","Hybrid","Hybrid + R","Dense + R*"] if not j else [""]*5)
    a.tick_params(axis="y",length=0)
    a.spines[["left","top","right"]].set_visible(False)
    a.grid(axis="x",color="#e0e6ef")
    a.set_axisbelow(True)
    a.axhline(3.5,color="#9daec2",ls=":")
    a.set_title(title,fontsize=10.5,weight="bold",loc="left")
fig.savefig(path/"figures/time_recall.pdf",metadata={"CreationDate":None},bbox_inches="tight")

fig,ax=plt.subplots(figsize=(7,2.85),layout="constrained")
depths=[1,3,5,10,20]
for i,m in enumerate(names):
    ys=[float(data[m][f"Recall@{k}"])*100 for k in depths]
    ax.plot(depths,ys,color=["#64748b","#0072B2","#00836B","#25346D","#B34B12"][i],
            label=["BM25","Dense","Hybrid","Hybrid + R","Dense + R*"][i],
            linestyle=["-","-","-","-","--"][i],marker=['s','o','v','D','x'][i],
            markersize=6 if i<3 else 5,linewidth=1.7,markerfacecolor='white' if i<3 else None)
ax.set(xticks=depths,ylim=(10,96),xlabel="Rank cutoff",ylabel="Recall (%)")
ax.set_axisbelow(True)
ax.grid(axis="y",color="#dde5ec")
ax.spines[["top","right"]].set_visible(False)
ax.legend(loc="center left",bbox_to_anchor=(1,0.5),frameon=False)
fig.savefig(path/"figures/recall_depth.pdf",metadata={"CreationDate":None},bbox_inches="tight")
