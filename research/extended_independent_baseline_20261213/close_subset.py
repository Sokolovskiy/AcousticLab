"""Freeze only complete records after the user's explicit stop instruction."""
import numpy as np
from evaluate import HERE, SPLITS, load_inputs, write

def close_subset():
    _,records,_=load_inputs()
    indices=[]
    incomplete=[]
    destination=HERE/'diagnostics/interrupted-partial'
    destination.mkdir(parents=True,exist_ok=True)
    for path in sorted((HERE/'raw').glob('[0-9][0-9][0-9][0-9].npz')):
        index=int(path.stem)
        try:
            with np.load(path) as data:
                assert str(data['record_id'])==records[index]['record_id']
                assert data['scores'].shape[1:]==(5,522) and np.isfinite(data['scores']).all()
            indices.append(index)
        except Exception as error:
            incomplete.append(dict(path=path.name,error=str(error)))
            path.rename(destination/path.name)
    write('evaluated-records.json',dict(original_indices=indices,records=[records[i]['record_id'] for i in indices],incomplete_preserved=incomplete))
    write('scope-amendment.json',dict(reason='User explicitly requested to finish using already processed recordings',
        complete_corpus_evaluation=False,planned_records=820,evaluated_records=len(indices),not_evaluated_records=820-len(indices),
        selection='Execution completion at user stop; convenience subset, not random; no quality-based selection',
        all_five_formats_on_same_records=True,final_holdout_accessed=False))
    print(dict(records=len(indices),by_split={s:sum(records[i]['split']==s for i in indices) for s in SPLITS},incomplete=incomplete))

if __name__=='__main__':
    close_subset()
