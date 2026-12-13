"""Reproduce the three legacy false positives without altering frozen decisions."""
import hashlib

import numpy as np
from scipy import signal

from build import HERE,BASE,ROOT,read,sha,write,analyze_audio
from duplicate_diagnostics import nondegenerate_correlation


def main():
    items={item['dataset'].lower()+':'+item['identifier']:item for item in read(HERE/'acquired.json')}
    results=[]
    for entry in read(HERE/'duplicates-report.json')['quarantine']:
        item=items[entry['record_id']]
        left=analyze_audio(HERE/'audio'/item['path'])[2]
        path=ROOT/entry['matches'][0]['path']
        key=hashlib.sha256(str(path).encode()).hexdigest()
        with np.load(BASE/'cache'/(key+'.npz')) as data:
            right=data['waveform']
        confirmed,stable=nondegenerate_correlation(left,right)
        left,right=sorted([left,right],key=len)
        left,right=left.astype(np.float64),right.astype(np.float64)
        centered=left-left.mean()
        corr=signal.correlate(right,centered,mode='valid',method='fft')
        sums=np.r_[0.,np.cumsum(right)]
        squares=np.r_[0.,np.cumsum(right*right)]
        length=len(left)
        variance=squares[length:]-squares[:-length]-(sums[length:]-sums[:-length])**2/length
        denominator=np.sqrt(np.maximum(variance,0)*np.sum(centered*centered))
        index=int(np.argmax(np.abs(corr)/np.maximum(denominator,1e-12)))
        results.append(dict(record_id=entry['record_id'],historical_path=str(path.relative_to(ROOT)),
            legacy_correlation=entry['matches'][0]['correlation'],nondegenerate_correlation=stable,
            legacy_peak_variance=float(variance[index]),legacy_peak_denominator=float(denominator[index]),confirmed_duplicate=confirmed))
    expected=read(HERE/'duplicate-validation.json')
    assert results==expected['matches']
    print(dict(reproduced_false_positives=len(results),confirmed_duplicates=sum(row['confirmed_duplicate'] for row in results)))


if __name__=='__main__':
    main()
