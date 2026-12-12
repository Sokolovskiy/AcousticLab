"""Expand the source-ID audit to legacy fname fields before ESC inference."""
from collections import defaultdict
from pathlib import Path
from study import ROOT,HERE,OUT,read,write,sha256

def main():
    plan=read(OUT/'plan.json');selected={r['source_id']:i for i,r in enumerate(plan['records']) if r['dataset']!='AudioSetStrong'}
    evidence=defaultdict(list)
    def walk(x,p):
        if isinstance(x,dict):
            value=x.get('fname')
            if isinstance(value,(str,int)) and str(value) in selected:
                evidence[str(value)].append(str(p.relative_to(ROOT)))
            for v in x.values():walk(v,p)
        elif isinstance(x,list):
            for v in x:walk(v,p)
    for folder in ('reports','research','models/validation'):
        for p in (ROOT/folder).rglob('*.json'):
            if HERE in p.parents or any(s in p.parts for s in ('deps','deps-qat075','managed_components','build','FSD50K.metadata','FSD50K.ground_truth')):continue
            if p.name in ('source-tree.json','ontology.json','zenodo-record.json'):continue
            try:walk(read(p),p)
            except (ValueError,UnicodeError):continue
    excluded=sorted(selected[s] for s in evidence)
    assert all(plan['records'][i]['dataset']=='ESC-50' for i in excluded)
    # Freeze the correction before these late-index sources have any model outputs.
    assert not any((OUT/'windows'/f'{i:04d}.npz').exists() for i in excluded)
    write(OUT/'eligibility-amendment.json',dict(reason='Legacy FSD validation manifests use fname; these ESC excerpts share earlier validation first sources despite different PCM',
        excluded_source_indices=excluded,excluded_sources=[dict(index=i,source_id=plan['records'][i]['source_id'],evidence=sorted(set(evidence[plan['records'][i]['source_id']]))) for i in excluded],
        excluded_before_source_predictions=True,plan_unchanged=True,plan_sha256=sha256(OUT/'plan.json'),
        primary_fsd=520,primary_esc=60-len(excluded),temporal_diagnostic=30,
        policy='Excluded sources remain as quarantined raw evidence; exclude from all reported quality/numerical/distribution/error aggregates'))
    print('Quarantined source indices',excluded,flush=True)

if __name__=='__main__':main()
