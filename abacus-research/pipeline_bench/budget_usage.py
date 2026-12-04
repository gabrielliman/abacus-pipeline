"""Budget usage per group and arm: samples drawn vs. budget, overshoot, rounds, and sampling cost / samples paired vs. mab.
Usage: python -I budget_usage.py results/camp*_runs.jsonl   (budget: camp1-cuad 50, *-bx 150, other CUAD 250)
"""
import json,sys,collections,statistics as st
rows={}
for p in sys.argv[1:]:
    for l in open(p):
        d=json.loads(l)
        if d.get("samples_drawn") is None: continue
        rows[(d["job"],d["arm"],d["seed"])]=d
def grp(job):
    pre=job.rsplit("-s",1)[0]
    return pre
B=lambda g: 50 if g=="camp1-cuad" else (150 if "-bx" in g else 250)
G=collections.defaultdict(lambda: collections.defaultdict(list))
for (job,arm,seed),d in rows.items():
    G[grp(job)][arm].append(d)
mab={}
for (job,arm,seed),d in rows.items():
    if arm=="mab": mab[(grp(job),seed)]=d
order=["mab","mabw256","rec","wave","stream0","stream1","stream2","spec1","wave-stream","auto-exact","auto-fast"]
for g in sorted(G):
    b=B(g); print(f"\n== {g} (budget {b})")
    print(f"{'arm':12} {'n':>3} {'samples':>8} {'over%':>6} {'max':>5} {'rounds':>7} {'cost/mab':>9} {'samples/mab':>11}")
    for arm in sorted(G[g],key=lambda a: order.index(a) if a in order else 99):
        L=G[g][arm]; s=[d["samples_drawn"] for d in L]; r=[d["rounds"] for d in L if d["rounds"] is not None]
        cr=[d["optimization_cost"]/mab[(g,d["seed"])]["optimization_cost"] for d in L if (g,d["seed"]) in mab and mab[(g,d["seed"])]["optimization_cost"]]
        sr=[d["samples_drawn"]/mab[(g,d["seed"])]["samples_drawn"] for d in L if (g,d["seed"]) in mab]
        print(f"{arm:12} {len(L):3} {st.mean(s):8.1f} {100*(st.mean(s)/b-1):6.1f} {max(s):5} {st.mean(r) if r else float('nan'):7.1f} {st.mean(cr):9.3f} {st.mean(sr):11.3f}")
