"""Summarize historical diagnostic logs without copying session contents."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
paths=sorted((ROOT/'reports').rglob('*.jsonl'))
results=[]
for path in paths:
    events=[json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    results.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        events=dict(Counter(e.get('event','unknown') for e in events)),
                        contains_score_vectors=any('scores' in e for e in events),
                        contains_pcm=any('pcm' in e or 'samples' in e for e in events)))
out=HERE/'historical-journals.json'
with out.open('x',encoding='utf-8') as handle:
    json.dump(results,handle,indent=2)
print(f'Audited {len(results)} historical session journals')
