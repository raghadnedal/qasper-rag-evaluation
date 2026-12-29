"""Second implementation. Independently audit post hoc CSVs on the private archive."""
import ast
from collections import Counter
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
ROOT = P.parents[1]
D = ROOT/'data/qasper'
S = P/'supplement'
A = P.parent/'qasper/phase7'
read = lambda name: pd.read_csv(S/(name+'.csv'),keep_default_na=False)


def check_terms():
    # Execute just the pure function, without loading models or connecting to a database.
    code = (ROOT/'src/evaluation/index_qasper.py').read_text()
    term = next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='terms')
    env = {'re':re}
    exec(ast.get_source_segment(code,term),env)
    assert env['terms']('F1? 41. 8 self - attention, A - B')==['f1?','41.8','self-attention,','a-b']
    assert env['terms']('F1 3. 14 cats. 4 . 2')==['f1','3.14','cats.','4','.','2']


def boot(diff):
    # Count how often each paper occurs, then weight the paper sums.
    groups=diff.groupby(level=0,sort=False).agg(['sum','size'])
    n=len(groups)
    assert n==393
    idx=np.random.default_rng(20261223).integers(n,size=(10000,n))
    freq=np.array([np.bincount(row,minlength=n) for row in idx])
    d=(freq@groups['sum'].values)/(freq@groups['size'].values)
    return [diff.mean(),*np.quantile(d,[.025,.975])]


def run():
    check_terms()
    with (D/'generation/test/results.jsonl').open() as f:
        frame=pd.DataFrame(list(map(json.loads,f)))
    flags=frame.references.map(lambda x:set(x)<={'Yes','No'})
    assert flags.sum()==710 and frame.conflict.sum()==195 and (flags & frame.conflict).sum()==175
    for m,g in frame.groupby('method'):
        b=read('boolean').set_index('method').loc[m]
        counts=Counter()
        for r in g[flags.loc[g.index] & ~g.conflict].itertuples():
            votes=set(r.references)
            assert len(votes)==1
            gold=votes.pop().lower()
            counts[gold]+=1
            # Alternative lexical implementation checked on the archived answers.
            parts=re.findall(r'\w+',r.answer.lower())
            word=parts[0] if parts else ''
            if r.abstain:
                counts['abstain']+=1
            elif word not in ('yes','no'):
                counts['unparsed']+=1
            elif word==gold:
                counts[gold+'_correct']+=1
            else:
                counts['opposite']+=1
        for k in ['yes','no','yes_correct','no_correct','abstain','unparsed','opposite']:
            assert b[k]==counts[k],(m,k)
        assert b.eligible==107 and b.conflicting==35
        assert np.isclose((counts['yes_correct']+counts['no_correct'])/107,b.accuracy)
        c=read('citations').set_index('method').loc[m]
        vals=[]
        for r in g[~g.abstain].itertuples():
            ids=set(re.findall(r'\[\s*[sS]\s*[0-9][^\]\n]*\]',r.answer))
            vals.append(len(ids & {'['+x+']' for x in r.sources})/max(1,len(ids)))
        assert c.answered==len(vals) and c.below_one==sum(x<1 for x in vals)
        np.testing.assert_allclose([c.all_validity,c.answered_validity],[sum(vals)/1094,np.mean(vals)])
    cov=read('coverage')
    prev=pd.read_csv(A/'coverage.csv',keep_default_na=False)
    prev.level=prev.level.str.lower()
    joined=cov.merge(prev,on=['method','stage','level'],validate='1:1')
    assert len(joined)==30
    for k in ['n','f1','abstain']:
        np.testing.assert_allclose(joined[k+'_x'],joined[k+'_y'])
    for _,v in cov.groupby(['method','stage']):
        assert list(v.level)==['none','partial','full']
        assert v.f1.is_monotonic_increasing and v.abstain.is_monotonic_decreasing
    prev=pd.read_csv(A/'changes.csv')
    prev=prev[(prev['pair']=='rerank-hybrid')&(prev.metric=='supplied')]
    np.testing.assert_allclose(read('changes'),prev.iloc[:,2:])
    rt=pd.read_json(D/'retrieval/test/results.jsonl',lines=True)
    extra=pd.read_json(D/'retrieval/exploratory_dense_rerank/test/results.jsonl',lines=True)
    for t in read("latency").itertuples():
        x=extra if t.method=="dense_rerank" else rt
        times=x.methods.apply(lambda v:v[t.method].get("estimated_total_ms",v[t.method].get("ms")))
        assert len(times)==t.n
        np.testing.assert_allclose([times.mean(),times.quantile(.5),times.quantile(.95)],
                                   [t.mean_ms,t.median_ms,t.p95_ms])
        for k in (1,3,5,10,20):
            stat=f"Recall@{k}"
            observed=x.methods.apply(lambda v:v[t.method]["best"][stat]).mean()
            target=pd.read_csv(A/'methods.csv').set_index("method").at[t.method,stat]
            assert np.isclose(observed,target)
    rev=[r for r in frame.itertuples() if r.supplied==1 and not r.f1 and
         set(r.references) in ({"Yes"},{"No"}) and
         r.answer.split("[")[0].strip(" .").lower() in ("no","yes")]
    assert len(rev)==6 and len({r.question_id for r in rev})==4
    assert all(r.answer.split("[")[0].strip(" .")!=r.references[0] for r in rev)
    wide=frame.pivot(index='question_id',columns='method',values='f1').loc[frame.question_id.unique()]
    wide.index=frame.drop_duplicates('question_id').paper_id
    r=rt.methods.apply(lambda x:x['rerank']['best']['Recall@5']-x['dense']['best']['Recall@5'])
    r.index=rt.paper_id
    np.testing.assert_allclose(read('posthoc').iloc[:,1:],[boot(r),boot(wide.rerank-wide.dense)],atol=1e-12)
    print("Tokenizer, saved panels, accuracy, validity, coverage, changes and both paired intervals verified.")


if __name__=='__main__':
    run()
