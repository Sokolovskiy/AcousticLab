"""Audit all published full intervals, including unmapped and excluded source records."""
import soundfile as sf
import numpy as np

from build import HERE,read,write,retain


def main():
    rows=[]
    for item in read(HERE/'acquired-household.json'):
        path=HERE/item['path']
        duration=sf.info(path).duration
        full=path.parents[2]/'meta_full'/path.parent.name/(item['identifier']+'_full.ann')
        for line in full.read_text().splitlines():
            if not line.strip():
                continue
            start,end,label=line.split('\t')
            if not 0<=float(start)<float(end)<=duration:
                rows.append(dict(record_id='tut-sed2016:'+item['identifier'],start=float(start),end=float(end),
                                 duration_seconds=duration,source_label=label,overrun_seconds=float(end)-duration))
    retain(HERE/'v2/source-interval-audit.json',dict(invalid_raw_intervals=rows,total=len(rows),
          policy='All original six-decimal intervals retained; canonical intervals strictly bounded without clamping'))
    records=read(HERE/'v2/dataset-manifest.json')['records']
    events=[event for record in records for event in record['original_annotation']['events']]
    lengths=np.array([event['end']-event['start'] for event in events])
    retain(HERE/'v2/event-statistics.json',dict(events=len(events),
          duration_seconds=dict(zip(['min','p05','median','p95','max'],map(float,np.quantile(lengths,[0,.05,.5,.95,1])))),
          under_250ms=int(np.sum(lengths<.25)),under_1s=int(np.sum(lengths<1)),over_10s=int(np.sum(lengths>10)),
          note='Measured annotation durations, not inferred acoustic temporality'))
    quality=read(HERE/'v2/annotation-quality.json')
    invalid=len(read(HERE/'v2/interval-quarantine.json')['events'])
    quarantine=read(HERE/'v2/duplicates-report.json')['quarantine']
    retain(HERE/'v2/quality-summary.json',dict(total_sources=len(records),quarantined_sources=len(quarantine),
           confirmed_exact_duplicates=sum(item['reason']=='confirmed_duplicate' for item in quarantine),
           conservative_legacy_false_positive_quarantine=3,raw_events=quality['raw_events'],canonical_events=quality['mapped_events'],
           invalid_mapped_intervals_omitted=invalid,semantic_unmapped_events=quality['unmapped_events']-invalid,
           manual_reviews=0,nonmusical_supplement_acquired=len(read(HERE/'acquired-household.json')),
           nonmusical_supplement_accepted=len(records)-len(read(HERE/'dataset-manifest.json')['records'])))
    print(dict(invalid_original_intervals=len(rows),maximum_overrun_seconds=max(row['overrun_seconds'] for row in rows)))


if __name__=='__main__':
    main()
