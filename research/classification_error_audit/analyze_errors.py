"""Attribute all saved target-model counterexamples using existing scores only."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT/'research/independent_extended_20261212/run-01'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    out = HERE/(sys.argv[1] if len(sys.argv)>1 else 'error-analysis-01')
    out.mkdir(exist_ok=False)
    plan = read(OLD/'plan.json')
    labels = [r['display_name'] for r in plan['labels']]
    vocab = {r['index'] for r in plan['vocabulary']}
    excluded = set(read(OLD/'metrics.json')['excluded_source_indices'])
    results=[]
    for e in read(OLD/'errors/counterexamples.json'):
        name=e['model']
        if name!='Original_FP32' and not name.startswith('extended_'):
            continue
        i=e['source_index']; record=plan['records'][i]
        with np.load(OLD/e['raw_npz']) as z:
            mean=z[name].mean(axis=0)
            base=z['Original_FP32'].mean(axis=0)
            ext=z['extended_fp32'].mean(axis=0)
            expected=record['expected']
            top=int(np.argmax(mean[:521])); btop=int(np.argmax(base)); etop=int(np.argmax(ext[:521]))
            notes=[]
            if btop not in expected:
                notes.append('original_fp32_top1_misses_direct_annotation')
            if name not in ('Original_FP32','extended_fp32') and etop in expected and top not in expected:
                notes.append('qat_training_and_integer_export_regression' if name=='extended_qat_int8' else 'format_export_regression_against_extended_fp32')
            if len(mean)==522 and np.argmax(mean)==521 and top in expected:
                notes.append('additional_output_displaces_positive_raw_top1')
            positive=[j for j in expected if mean[j]>=.3]
            accepted=np.argsort(-mean,kind='stable')
            threshold=np.full(len(mean),.3)
            if len(mean)==522:
                threshold[521]=.768 if name in ('extended_int8','extended_qat_int8') else .781
            visible=accepted[mean[accepted]>=threshold[accepted]][:5]
            if not positive:
                notes.append('no_annotated_positive_above_0.3')
            elif not any(j in visible for j in positive):
                notes.append('positive_above_0.3_hidden_by_top5')
            if record['dataset']!='FSD50K' or int(np.argmax(mean)) not in vocab:
                notes.append('top1_negative_not_established_by_annotation_scope')
            if not notes:
                notes.append('unresolved_direct_label_ranking_error')
            results.append(dict(model=name,source_index=i,source_id=record['source_id'],dataset=record['dataset'],
                expected=e['expected'],historical_status=e['status'],excluded_from_prior_final_metrics=i in excluded,
                original_top1=labels[btop],general_top1=labels[top],raw_top1=labels[int(np.argmax(mean))],
                positive_scores={labels[j]:float(mean[j]) for j in expected},above_0_3_positives=[labels[j] for j in positive],
                visible_top5=[labels[j] for j in visible],observations=notes,
                confirmed_preprocessing_cause=False,confirmed_postprocessing_corruption=False,
                historical_ui_cause='Not assignable without synchronized session evidence',raw_npz=e['raw_npz']))
    (out/'attribution.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={name:dict(cases=sum(r['model']==name for r in results),observations=dict(Counter(n for r in results if r['model']==name for n in r['observations']))) for name in dict.fromkeys(r['model'] for r in results)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
