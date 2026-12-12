"""Validate diagnostic artifacts and report links without invoking model builders."""
import json,hashlib,re
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def main():
    summary=read('experiment-summary.json');scores=np.load(OUT/'scores.npz')
    assert np.load(OUT/'identical-mel.npy').shape==(154,96,64)
    for key in scores.files:
        assert scores[key].shape==(154,521) and np.isfinite(scores[key]).all(),key
        if key in summary:
            assert abs(float(np.abs(scores['fp32']-scores[key]).mean())-summary[key]['mae'])<1e-12,key
    full=read('full-test-analysis.json');assert len(full['classes'])==521
    assert full['windows']==6768 and full['videos']==361
    sup=read('supplement.json');assert all(c['match'] for c in sup['provenance_checks'].values())
    assert max(c['int8_max_abs'] for c in sup['cached_replay'])==0
    assert sup['calibration_overlap']==dict(video_ids=0,exact_audio_hashes=0)
    sense=read('frontend-sensitivity.json')
    assert sense['worst']['integer_input_changed_elements']==1
    assert sense['worst']['max_integer_input_difference']==1
    assert sense['backend']['reference_max_change']==sense['worst']['output_max_difference']
    protected=read('integrity-before.json')
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in protected.items())
    report=(OUT/'REPORT.uk.md').read_text(encoding='utf-8');links=re.findall(r'\]\(([^)]+)\)',report)
    assert all((OUT/p).exists() for p in links),[p for p in links if not (OUT/p).exists()]
    output=dict(passed=True,score_matrices=len(scores.files),classes=521,identical_mel_windows=154,
        verified_report_links=len(links),unchanged_protected_files=len(protected))
    (OUT/'verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output))
if __name__=='__main__':main()
