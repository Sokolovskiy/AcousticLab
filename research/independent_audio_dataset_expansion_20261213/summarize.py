"""Compute measured corpus statistics, coverage and reproducibility inventories."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from build import HERE, BASE, ROOT, read, sha, write
STAGE = HERE
if (HERE/'v2/dataset-manifest.json').exists():
    HERE = HERE/'v2'


def statistics(rows):
    durations = np.array([row['acoustics']['duration_seconds'] for row in rows])
    return dict(records=len(rows), known_parent_ids=len({row['parent_recording_id'] for row in rows}),
                independent_known_groups=len({row['related_group'] for row in rows}),
                corpora=dict(Counter(row['dataset'] for row in rows)),
                duration_by_corpus={dataset:sum(row['acoustics']['duration_seconds'] for row in rows if row['dataset']==dataset) for dataset in sorted({row['dataset'] for row in rows})},
                duration_seconds=float(durations.sum()),
                duration_distribution=dict(zip(('min','p05','median','p95','max'),map(float,np.quantile(durations,[0,.05,.5,.95,1])))),
                sample_rates=dict(Counter(str(row['acoustics']['sample_rate']) for row in rows)),
                channels=dict(Counter(str(row['acoustics']['channels']) for row in rows)),
                splits=dict(Counter(row['split'] for row in rows)),
                states=dict(Counter(state for row in rows for state in row['original_annotation']['clip_states'])),
                supported_classes=sum(any(row['original_annotation']['clip_states'][index]=='Positive' for row in rows) for index in range(522)),
                multilabel_records=sum(row['original_annotation']['clip_states'].count('Positive')>1 for row in rows),
                timed_records=sum(bool(row['original_annotation'].get('events')) for row in rows),
                mapped_events=sum(len(row['original_annotation'].get('events',[])) for row in rows),
                original_events=sum(len(row.get('source_original_annotation',{}).get('events',[])) for row in rows),
                overlapping_event_pairs=sum(a['start']<b['end'] and b['start']<a['end'] for row in rows
                    for i,a in enumerate(row['original_annotation'].get('events',[])) for b in row['original_annotation'].get('events',[])[i+1:]),
                manually_reviewed=0)


def main():
    rows = read(HERE / 'dataset-manifest.json')['records']
    old = read(BASE / 'dataset-manifest.json')['records']
    labels = read(HERE / 'class-mapping.json')['classes']
    by_name = {row['display_name']: int(row['index']) for row in labels}
    source_map = {'FMA':{'Music':'Music','Pop':'Pop music','Hip-Hop':'Hip hop music','Rock':'Rock music','Folk':'Folk music','Electronic':'Electronic music'},
                  'LibriSpeech':{'read human speech':'Speech'},
                  'TUT-SED2017':{'car':'Car','people walking':'Walk, footsteps','people speaking':'Speech'}}
    write(HERE/'source-class-mapping.json',dict(canonical_sha256=read(HERE/'class-mapping.json')['canonical_sha256'],
          mappings={dataset:{key:dict(index=by_name[name],display_name=name) for key,name in mapping.items()} for dataset,mapping in source_map.items()},
          unmapped_policy='Unknown; preserve original source annotations; no inferred instrumental/vocal labels'))
    write(HERE/'human-reviewed-annotations.json',dict(annotations={},manually_reviewed=0,imported_annotations_are_manual_reviews=False))
    before, after = statistics(old), statistics(rows)
    write(HERE / 'dataset-statistics.json', dict(before=before, after=after))
    classes = []
    for index,label in enumerate(labels):
        item = dict(label, before_positive=sum(row['original_annotation']['clip_states'][index]=='Positive' for row in old))
        item.update({state:sum(row['original_annotation']['clip_states'][index]==state for row in rows) for state in ('Positive','Negative','Unknown')})
        item['by_split'] = {split:{state:sum(row['split']==split and row['original_annotation']['clip_states'][index]==state for row in rows)
                           for state in ('Positive','Negative','Unknown')} for split in ('development','validation','holdout')}
        item['metric_scope'] = 'TUT closed-vocabulary audible target classes only; limited support' if item['Positive'] and item['Negative'] else 'Insufficient verified negatives for unrestricted Precision/F1/AP or exhaustive Recall'
        classes.append(item)
    buckets = lambda key: {name:sum(low<=item[key]<=high for item in classes) for name,low,high in
                          [('0',0,0),('1-9',1,9),('10-19',10,19),('20-49',20,49),('50+',50,1000000)]}
    write(HERE / 'class-coverage.json', dict(classes=classes, buckets_before=buckets('before_positive'),buckets_after=buckets('Positive')))
    with (HERE / 'class-coverage.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['index','mid','display_name','before_positive','Positive','Negative','Unknown','metric_scope'])
        writer.writeheader()
        writer.writerows({key:item[key] for key in writer.fieldnames} for item in classes)
    families = {
        'Speech':['Speech'], 'Conversation':['Conversation'], 'Music':['Music'], 'Musical instruments':['Musical instrument'],
        'Household appliances':['Vacuum cleaner','Toothbrush','Microwave oven','Water tap, faucet'],
        'Household objects':['Cutlery, silverware','Dishes, pots, and pans','Cupboard open or close','Drawer open or close'],
        'Electronic sounds':['Alarm clock','Telephone','Beep, bleep','Buzzer'],
        'Human vocalizations':['Laughter','Sneeze','Cough','Snoring','Baby cry, infant cry','Breathing','Children shouting','Shout'],
        'Office sounds':['Computer keyboard','Typing','Writing','Knock','Creak'],
        'Transport sounds':['Car','Car passing by','Vehicle horn, car horn, honking','Train','Helicopter','Aircraft','Bus','Truck','Bicycle'],
        'Mechanical sounds':['Engine','Engine starting','Chainsaw','Sawing'],
        'Animal sounds':['Dog','Cat','Pig','Cattle, bovinae','Chicken, rooster','Sheep','Frog','Crow','Insect','Cricket','Bird vocalization, bird call, bird song'],
        'Environmental sounds':['Rain','Wind','Thunderstorm','Waves, surf','Fire']}
    general = []
    for family,names in families.items():
        indices = [int(label['index']) for label in labels if label['display_name'] in names]
        general.append(dict(family=family,canonical_names=names,indices=indices,
                            before=sum(any(row['original_annotation']['clip_states'][i]=='Positive' for i in indices) for row in old),
                            after=sum(any(row['original_annotation']['clip_states'][i]=='Positive' for i in indices) for row in rows)))
    write(HERE / 'general-category-coverage.json', dict(policy='Explicit selected canonical classes; no inferred ancestors; not complete family coverage',families=general))
    quality = dict(imported_review_status='pending',human_reviewed=0,confidence_not_supplied=True,
                   raw_events=after['original_events'],mapped_events=after['mapped_events'],
                   unmapped_events=after['original_events']-after['mapped_events'],
                   all_mapped_intervals_checked=True, overlap_pairs=after['overlapping_event_pairs'],
                   negatives_scope='TUT 2017 Car/Walk; TUT 2016 exact scene-specific target classes listed in supplement-source-mapping.json; published all-audible-event protocol',
                   speech_negatives_prohibited='children class mixes talking and yelling; absence of people speaking is not absence of Speech',
                   source_timing_limitation='TUT additional listeners verified presence, not onset/offset',
                   metric_eligible=[dict(index=item['index'],name=item['display_name'],positive=item['Positive'],negative=item['Negative'],by_split=item['by_split'])
                                    for item in classes if item['Positive'] and item['Negative']],
                   unrestricted_522_class_metrics_eligible=False)
    write(HERE / 'annotation-quality.json',quality)
    artifacts=[]
    for path in sorted(STAGE.rglob('*')):
        if not path.is_file() or any(part in path.parts for part in ('deps','__pycache__','cache','local-review','.pytest_cache')):
            continue
        if path.suffix in ('.mp3','.wav','.flac','.zip','.gz') or path.name=='tracks.csv':
            artifacts.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=sha(path),
                                  purpose='Original publisher bytes or immutable audio hardlink',
                                  restore='Run acquire.py and build.py in a separate empty directory; verify saved SHA256. Archive member metadata in acquired.json and source_original_annotation.',
                                  backup_status='Local only; independent backup unconfirmed'))
    write(HERE / 'excluded-artifacts.json',artifacts)
    sys.path.insert(0,str(ROOT / 'research/independent_extended_20261212/deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (HERE / 'figures').mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(12,5))
    positions=np.arange(len(general))
    ax.bar(positions-.2,[item['before'] for item in general],width=.4,label='До')
    ax.bar(positions+.2,[item['after'] for item in general],width=.4,label='Після')
    ax.set_xticks(positions,[item['family'] for item in general],rotation=45,ha='right')
    ax.set_ylabel('Записи з підтвердженими позитивними мітками');ax.legend();fig.tight_layout();fig.savefig(HERE/'figures/coverage.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    axes[0].hist([row['acoustics']['duration_seconds'] for row in rows],bins=[0,2,5,10,20,40,100,200,400]);axes[0].set_xlabel('Секунди');axes[0].set_title('Тривалість')
    for ax,key in zip(axes[1:],('sample_rates','channels')):
        ax.bar(after[key].keys(),after[key].values());ax.set_title(key);ax.tick_params(axis='x',rotation=45)
    fig.tight_layout();fig.savefig(HERE/'figures/distributions.png',dpi=150);plt.close(fig)
    write(HERE / 'plot-environment.json',dict(matplotlib=matplotlib.__version__,numpy=np.__version__))
    print(json.dumps(dict(before=before,after=after,buckets_before=buckets('before_positive'),buckets_after=buckets('Positive')),indent=2))


if __name__ == '__main__':
    main()
