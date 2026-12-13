"""Validate all reused historical cache headers against current source bytes."""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from build import HERE, BASE, ROOT, read, sha, write


def check(item):
    if 'error' in item:
        return dict(path=item['path'], status='previous_decode_error', error=item['error'])
    key = hashlib.sha256(str(ROOT / item['path']).encode()).hexdigest()
    cache = BASE / 'cache' / (key + '.npz')
    assert cache.exists(), cache
    digest = sha(ROOT / item['path'])
    with np.load(cache) as data:
        assert str(data['file_hash']) == item['sha256'] == digest
        assert str(data['pcm_hash']) == item['decoded_pcm_sha256']
    return dict(path=item['path'],sha256=digest,status='verified')


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(check, read(BASE/'overlap-audit.json')['historical_audio']))
    result = dict(files=rows,verified=sum(row['status']=='verified' for row in rows),
                  decode_errors=sum(row['status']=='previous_decode_error' for row in rows))
    write(HERE/'historical-cache-verification.json',result)
    print({key:value for key,value in result.items() if key!='files'})
