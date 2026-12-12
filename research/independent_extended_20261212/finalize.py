"""Validate reviewed deliverables and seal an additional final evidence ledger."""
from collections import Counter
import csv
import re
from pathlib import Path
from study import ROOT,HERE,OUT,read,write,sha256

def main():
    verification=read(OUT/'verification.json');assert verification['passed']
    previous=read(OUT/'evidence-sha256.json')
    for name,h in previous.items():assert sha256(HERE/name)==h,name
    metrics=read(OUT/'metrics.json');review=read(OUT/'report-review.json')
    assert review['metrics_sha256']==sha256(OUT/'metrics.json')
    assert review['final_report_sha256']==sha256(HERE/'REPORT.final.uk.md')
    excluded=set(metrics['excluded_source_indices'])
    cases=read(OUT/'errors/counterexamples.json')
    for r in cases:
        assert r['source_index'] not in excluded
        assert (OUT/r['raw_npz']).is_file() and (OUT/r['timeline']).is_file()
    counts=Counter(r['model'] for r in cases)
    assert len(counts)==10 and all(n>=10 for n in counts.values())
    for doc in (HERE/'REPORT.final.uk.md',HERE/'REPORT.uk.md',HERE/'README.md'):
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
            if not target.startswith(('http://','https://','#')):assert (doc.parent/target).exists(),target
    with (OUT/'comparison.csv').open(encoding='utf-8-sig') as f:assert len(list(csv.DictReader(f)))==10
    with (OUT/'per-class.csv').open(encoding='utf-8-sig') as f:assert len(list(csv.DictReader(f)))==1880
    from PIL import Image
    for p in (OUT/'figures').glob('*.png'):
        with Image.open(p) as im:im.verify()
    write(OUT/'final-verification.json',dict(passed=True,original_verification_passed=True,
        previous_evidence_ledger_entries_verified=len(previous),raw_sources=610,evaluated_sources=605,evaluated_windows=12679,
        quarantined_validation_sources=5,known_prior_global_test_reuse=dict(FSD50K=520,AudioSetStrong=30),
        novel_by_known_source_ID_ESC_sources=55,fully_novel_500_source_blind_test_achieved=False,
        reviewed_report_sha256=sha256(HERE/'REPORT.final.uk.md'),counterexamples=len(cases),
        counterexample_sources_and_files_verified=True,all_local_report_links_verified=True,all_png_files_verified=True))
    evidence={str(p.relative_to(HERE)):sha256(p) for p in sorted(HERE.rglob('*')) if p.is_file() and p.suffix not in ('.wav','.pyc','.log') and p.name!='final-evidence-sha256.json'}
    write(OUT/'final-evidence-sha256.json',evidence)
    print('Reviewed report, figures, raw evidence and previous ledger verified',flush=True)

if __name__=='__main__':main()
