"""Reproduce human means, agreement and paired intervals from the supplied CSV.

Run with Python 3 (standard library only). No access codes, network, private
repository, unblinding file, or third-party packages are needed.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import random


def ordinal_alpha(units):
    frequency=Counter(value for unit in units for value in unit)
    n=sum(frequency.values())
    def distance(a,b):
        lo,hi=sorted((a,b))
        return (sum(frequency[k] for k in range(lo,hi+1))-(frequency[lo]+frequency[hi])/2)**2
    observed=sum(sum(distance(a,b) for i,a in enumerate(unit) for j,b in enumerate(unit) if i!=j)/(len(unit)-1) for unit in units)/n
    expected=sum(frequency[a]*frequency[b]*distance(a,b) for a in frequency for b in frequency if a!=b)/(n*(n-1))
    return None if expected==0 else 1-observed/expected


def analyze():
    with Path(__file__).with_name('human_ratings_anonymized.csv').open(encoding='utf-8',newline='') as file:rows=list(csv.DictReader(file))
    assert len(rows)==42
    assert len({(r['assessor'],r['report_id']) for r in rows})==42
    reports=defaultdict(list)
    for r in rows:
        r['factual_correctness']=int(r['factual_correctness']);r['usefulness']=int(r['usefulness'])
        assert 1<=r['factual_correctness']<=5 and 1<=r['usefulness']<=5
        reports[r['report_id']].append(r)
    assert len(reports)==21 and all(len(rr)==2 and len({r['assessor'] for r in rr})==2 for rr in reports.values())
    variants=sorted({r['variant'] for r in rows});cases=sorted({r['case'] for r in rows})
    result={'ratings':len(rows),'reports':len(reports),'assessors':len({r['assessor'] for r in rows}),'variants':{},'agreement':{},'contrasts':{}}
    for v in variants:
        rr=[r for r in rows if r['variant']==v];stats={'ratings':len(rr),'unsupported_yes':sum(r['unsupported_claim_flag']=='yes' for r in rr)}
        for metric in ['factual_correctness','usefulness']:
            means=[sum(r[metric] for r in rr if r['case']==case)/2 for case in cases]
            stats[metric]=sum(means)/len(cases)
        result['variants'][v]=stats
    for metric in ['factual_correctness','usefulness']:
        result['agreement'][metric]=ordinal_alpha([[r[metric] for r in rr] for rr in reports.values()])
        means={(case,v):sum(r[metric] for r in rows if r['case']==case and r['variant']==v)/2 for case in cases for v in variants}
        for a,b in zip(variants,variants[1:]):
            differences=[means[case,b]-means[case,a] for case in cases]
            rng=random.Random(20261127)
            draws=sorted(sum(rng.choices(differences,k=7))/7 for _ in range(10000))
            result['contrasts'][metric+':'+b+' minus '+a]={'mean_difference':sum(differences)/7,'interval':[draws[249],draws[9749]]}
    return result


if __name__=='__main__':print(json.dumps(analyze(),indent=2))
