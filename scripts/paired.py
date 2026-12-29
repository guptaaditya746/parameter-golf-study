from pathlib import Path
import math
import statistics as st
import json

from gpu import same_gpu


def contrast(xs):
    delta=[a-b for a,b in xs]
    assert len(delta)==5 and all(math.isfinite(x) for x in delta)
    m=st.mean(delta)
    ci=2.776*st.stdev(delta)/math.sqrt(len(delta))
    return dict(mean=m,range95=[m-ci,m+ci],improved=sum(x<0 for x in delta))


def summarize(rows):
    same_gpu(rows)
    by_key={}
    for run in rows:
        c=run["config"]
        key=c["width"],c["steps"],c["shared"],c["seed"]
        if key in by_key or c["hashes"]!=rows[0]["config"]["hashes"]:
            raise ValueError("duplicate or incomparable state")
        by_key[key]=run
    results={}
    precision='adaptive' in rows[0]
    for width,steps in sorted({k[:2] for k in by_key}):
        matched=[[by_key[(width,steps,shared,seed)] for seed in range(5)] for shared in (False,True)]
        entry={}
        if precision:
            for label,models in zip(("independent","shared"),matched):
                if any(m["adaptive"]["payload_bytes"]>m["uniform5"]["payload_bytes"] for m in models):
                    raise ValueError("byte budget exceeded")
                entry[label]={
                    "difference":contrast([(m["adaptive"]["test_bpb"],m["uniform5"]["test_bpb"]) for m in models]),
                    "uniform5_copies":sum(m["adaptive"]==m["uniform5"] for m in models),
                    "mean_bytes_saved":st.mean(m["uniform5"]["payload_bytes"]-m["adaptive"]["payload_bytes"] for m in models),
                    "four_minus_five":contrast([(m["uniform4"]["test_bpb"],m["uniform5"]["test_bpb"]) for m in models]),
                    "five_minus_full":contrast([(m["uniform5"]["test_bpb"],m["fp32"]["test_bpb"]) for m in models])}
        else:
            a,b=matched
            assert all(i['tokens']==j['tokens'] for i,j in zip(a,b))
            entry=dict(bpb=contrast([(v["test_bpb"],u["test_bpb"]) for u,v in zip(a,b)]),
                       size_ratio=b[0]["params"]/a[0]["params"],
                       median_duration_ratio=st.median(v['elapsed']/u['elapsed'] for u,v in zip(a,b)))
        results[f"{width}-{steps}"]=entry
    return results


if __name__=="__main__":
    report=summarize(json.loads(Path("results/study.json").read_text()))
    Path("results/paired.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
