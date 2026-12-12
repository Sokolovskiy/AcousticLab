"""Verify final audit evidence, protected files and diagnostic acceptance bounds."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=HERE/'run-05'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def main():
    protected=read(RUN/'protected-before.json')
    for path,expected in protected.items():
        assert digest(Path(path))==expected,path
    for name,expected in read(RUN/'output-sha256.json').items():
        assert digest(RUN/name)==expected,name
    for record in read(RUN/'evidence-manifest.json'):
        path=ROOT/record['path']
        assert path.stat().st_size==record['bytes']
        assert digest(path)==record['sha256'],str(path)
    replay=read(RUN/'replay.json')
    assert len(replay)==60
    assert all(r['worker_vs_direct']['max_abs']==0 for r in replay)
    assert max(r['current_vs_historical']['max_abs'] for r in replay)<1e-4
    pre=read(RUN/'preprocessing.json')
    assert sum(r['windows'] for r in pre)==188
    assert all(r['pcm_buffer_max_abs']==r['historical_mel_max_abs']==0 for r in pre)
    assert max(r['official_vs_numpy_mel']['max_abs'] for r in pre)<.001
    assert max(r['official_vs_numpy_fp32_scores']['max_abs'] for r in pre)<1e-4
    cases=read(RUN/'counterexamples.json')
    assert len(cases)==10 and all(len(c['models'])==6 for c in cases)
    assert len(read(HERE/'error-analysis-01/attribution.json'))==90
    suites=ET.parse(HERE/'verified-tests.xml').getroot().findall('testsuite')
    assert sum(int(s.attrib['tests']) for s in suites)==138
    assert all(int(s.attrib['failures'])==int(s.attrib['errors'])==int(s.attrib['skipped'])==0 for s in suites)
    report=HERE/'REPORT.uk.md'
    assert report.is_file()
    result=dict(passed=True,protected_files=len(protected),replay_pairs=60,matched_windows=188,
                attributed_counterexamples=90,tests=138,report_sha256=digest(report))
    (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
