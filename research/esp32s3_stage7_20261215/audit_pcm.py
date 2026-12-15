"""Check decoded PCM using the exact historical rate/shape header convention."""
import hashlib
import json
import numpy as np
import soundfile as sf
from prepare import HERE, ROOT, historical_index, read, write


def audit():
    _, hashes, inputs = historical_index()
    assert inputs == read(HERE / 'historical-inputs.json')
    records = read(HERE / 'data-manifest.json')['records']
    rows, seen, duplicates = [], {}, []
    for row in records:
        audio, rate = sf.read(ROOT / row['path'], dtype='float32', always_2d=True)
        audio = np.asarray(audio, dtype='<f4')
        header = json.dumps([int(rate), list(audio.shape)], separators=(',', ':')).encode()
        checksum = hashlib.sha256(header + audio.tobytes(order='C')).hexdigest()
        assert checksum not in hashes, f'Historical decoded PCM overlap: {row["filename"]}'
        if checksum in seen:
            previous = seen[checksum]
            assert previous['group'] == row['group'], 'Cross-author duplicate must be excluded'
            duplicates.append([previous['filename'], row['filename']])
        seen[checksum] = row
        rows.append(dict(filename=row['filename'], decoded_pcm_sha256=checksum, sample_rate=rate, shape=list(audio.shape)))
    write(HERE / 'pcm-audit.json', dict(historical_hash_tokens=len(hashes), historical_matches=[],
        within_author_duplicates=duplicates, cross_author_duplicates=[], records=rows,
        convention='SHA256(compact JSON [rate,shape] + little-endian float32 interleaved PCM); identical to historical core.pcm_hash'))


if __name__ == '__main__':
    audit()
