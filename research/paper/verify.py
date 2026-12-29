"""Offline checks against the committed aggregate files. Run without -O."""
from pathlib import Path
import csv
import json
import re

paper = Path(__file__).resolve().parent
source = paper.parent / 'qasper'
data = source / 'phase7'
md = (paper/'manuscript.md').read_text()
tex = (paper/'manuscript.tex').read_text()
bib = (paper/'references.bib').read_text()
assert '<!--' not in tex
keys = re.findall(r'@\w+\{(\w+),',bib)
assert keys == list(dict.fromkeys(re.findall(r'\\cite\{(\w+)\}',tex)))
assert len(keys)==12 and all(url in md for url in re.findall(r'url=\{([^}]+)',bib))
for f in data.glob('*.pdf'):
    if f.stem in ("latency","retrieval"): continue
    assert f.name in md and f.name in tex
    assert f.read_bytes()==(paper/'figures'/f.name).read_bytes()
assert len(list(data.glob('*.pdf')))==6

def rows(name):
    with (data/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def pct(value):
    return f'{100*float(value):.2f}'.replace('-', '−')

def check(value):
    assert value in md and value.replace('–','--') in tex, value

methods = rows('methods')
for r in methods:
    for k in ['retrieved','supplied','validity','f1']:
        check(pct(r[k]))
    check(f'{float(r["ms"]):.3f}')
    if r['method']!='dense_rerank':
        for k in ['Hit@5','Recall@20','em','abstain']:
            check(pct(r[k]))
for r in rows('intervals'):
    for k in ['delta','lower','upper']:
        check(pct(r[k]))
for r in rows('bounds'):
    check(pct(r['lower'])+'–'+pct(r['upper']))
for r in rows('coverage'):
    if r['method']=='all' and r['stage']=='supplied':
        check(f'{int(r["n"]):,}')
        check(pct(r['f1']))
s = json.loads((source/'preparation.json').read_text())['splits']['test']
assert s['questions']==sum(s[k] for k in ('mixed','unanswerable','no_complete_evidence','eligible'))
for k in ('questions','mixed','unanswerable','no_complete_evidence','eligible','papers'):
    check(f'{s[k]:,}')
for k in ('clipped','loss','lost_full','abstain','judge_failed','grounded_zero','unsupported_exact','zero_full'):
    check(f'{sum(int(r[k]) for r in rows("errors")):,}')
print("Aggregate value, figure and bibliography checks passed.")

def supplement(name):
    with (paper/"supplement"/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))

def row(table, values):
    block=md.split(f"Table {table}. ")[1].split("\n\n")[1]
    expected="| "+" | ".join(map(str,values))+" |"
    assert expected in block,expected
    assert " & ".join(map(str,values)).replace("–","--") in tex,expected

labels={"bm25":"BM25","dense":"Dense","hybrid":"Hybrid","rerank":"H+R","dense_rerank":"D+R*"}
for r in supplement("boolean"):
    row(7,[labels[r['method']],r['yes_correct'],r['no_correct'],r['opposite'],r['abstain'],
           r['unparsed'],pct(r['accuracy'])])
for r in supplement("citations"):
    row(6,[labels[r["method"]],f"{int(r['answered']):,}",pct(r['all_validity']),pct(r['answered_validity'])])
for m in labels:
    a=[r for r in supplement('coverage') if r["method"]==m and r["stage"]=="supplied"]
    row(4,[labels[m],*[f"{pct(r['f1'])} ({r['n']})" for r in a]," / ".join(pct(r['abstain']) for r in a)])
for r in supplement("posthoc"):
    check(f"{pct(r['lower'])} to {pct(r['upper'])}")
    check(pct(r["hr_minus_dense"]))
for r in supplement("changes"):
    check(pct(r["mean_change"]))
for f in re.findall(r'\]\((figures/.*?\.pdf)\)',md):
    raw=(paper/f).read_bytes()
    assert f in tex and raw.startswith(b"%PDF") and b"/Subtype /Image" not in raw
assert len(re.findall(r'\\includegraphics',tex))==6
assert set(re.findall(r'\\cite\{(\w+)\}',tex))==set(keys)
print("Supplementary tables, intervals and six vector figure links verified.")
for r in supplement("latency"):
    for k in ("mean_ms","median_ms","p95_ms"):
        check(f"{float(r[k]):.3f}")
for r in methods:
    m=r["method"]
    agg={"bm25":"37.49","dense":"55.24","hybrid":"49.51","rerank":"60.46","dense_rerank":"60.58"}
    row(2,[labels[m],pct(r["retrieved"]),agg[m],*[pct(r[k]) for k in
           ("Hit@5","Recall@20","f1","em","abstain")]])
assert md.count("Wen tau")==0 and bib.count("{Wen-tau} Yih")==2
assert set(re.findall(r'url=\{([^}]+)',bib))==set(re.findall(r'\\href\{([^}]+)',bib))
print("Timing values, Table 2 and linked records checked.")
