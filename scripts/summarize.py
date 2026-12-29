from pathlib import Path
import json
import statistics as stat
import math
import sys
import hashlib

from gpu import same_gpu


def gather(repo, sets, count):
    root = Path(repo)
    rows = [json.loads(p.read_bytes()) for s in sets for p in Path("runs",s).glob("*/result.json")]
    if len(rows) != count:
        raise ValueError(f"{len(rows)}/{count}")
    same_gpu(rows)
    groups = {}
    code = hashlib.sha256((Path('marin-speedrun/scripts/byte_lm.py')).read_bytes()).hexdigest()
    for row in rows:
        c=row['config']
        assert c['hashes']==rows[0]['config']['hashes']
        assert c['code']==code
        key=(c['width'],c['steps'],c['seed'])
        pair=groups.setdefault(key,{})
        assert c['shared'] not in pair
        pair[c['shared']]=row
    output = root/'results/study.json'
    output.write_text(json.dumps(sorted(rows,key=lambda r:tuple(r["config"][x] for x in ("width","steps","seed","shared"))),indent=2,allow_nan=False)+"\n")
    golf="adaptive" in rows[0]
    table=["| Width | Steps | Comparison | Reference | Candidate | Paired change (95% t interval) |","|---:|---:|---|---:|---:|---:|"]
    for width,steps in sorted({k[:2] for k in groups}):
        matched=[groups[width,steps,i] for i in range(5)]
        assert all(len(x)==2 for x in matched)
        if golf:
            arms=[(label,[pair[shared]["uniform5"]["test_bpb"] for pair in matched],
                  [pair[shared]["adaptive"]["test_bpb"] for pair in matched]) for label,shared in [('Independent',False),('Shared',True)]]
        else:
            arms=[("Independent → shared",[pair[False]["test_bpb"] for pair in matched],[pair[True]["test_bpb"] for pair in matched])]
        for label,a,b in arms:
            diffs=[v-u for u,v in zip(a,b)]
            diff=stat.mean(diffs)
            margin=2.776*stat.stdev(diffs)/math.sqrt(5)
            table.append(f"| {width} | {steps} | {label} | {stat.mean(a):.5f} | {stat.mean(b):.5f} | {diff:+.5f} [{diff-margin:+.5f}, {diff+margin:+.5f}] |")
    (root/'results/study.md').write_text("# Test bits per byte\n\n"+'\n'.join(table)+"\n")
    print(repo,table[-1])
    return rows
