"""Exploratory assessor-omission sensitivity; the full primary sample is unchanged."""
from collections import defaultdict
from pathlib import Path
import csv
import json

with Path(__file__).with_name('human_ratings_anonymized.csv').open(encoding='utf-8',newline='') as file:ratings=list(csv.DictReader(file))
variants=sorted({r['variant'] for r in ratings});people=sorted({r['assessor'] for r in ratings});result=[]
for person in people:
    values=defaultdict(list)
    for r in ratings:
        if r['assessor']!=person:values[r['case'],r['variant']].append(int(r['usefulness']))
    means={v:sum(sum(a)/len(a) for (case,variant),a in values.items() if variant==v)/7 for v in variants}
    result.append({'omitted_assessor':person,'synthesis_minus_baseline':means[variants[1]]-means[variants[0]],'guardrail_minus_synthesis':means[variants[2]]-means[variants[1]]})
print(json.dumps(result,indent=2))
