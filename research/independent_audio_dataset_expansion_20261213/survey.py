"""Record bounded availability probes and retain publisher documentation."""
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
PROBES = {
    'DESED': 'https://zenodo.org/records/3562885/files/real_data.tar.gz?download=1',
    'UrbanSound8K': 'https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz?download=1',
    'AudioSet Strong': 'https://storage.googleapis.com/us_audioset/youtube_corpus/strong/audioset_eval_strong.tsv',
    'MUSAN': 'https://www.openslr.org/resources/17/musan.tar.gz',
    'LibriSpeech': 'https://www.openslr.org/resources/12/test-clean.tar.gz',
    'FMA': 'https://os.unil.cloud.switch.ch/fma/fma_small.zip',
    'TUT-SED2017': 'https://zenodo.org/records/1040179/files/TUT-sound-events-2017-evaluation.audio.zip?download=1',
}
DOCS = {
    'DESED': 'https://raw.githubusercontent.com/turpaultn/DESED/master/README.md',
    'UrbanSound8K': 'https://raw.githubusercontent.com/soundata/soundata/main/soundata/datasets/urbansound8k.py',
    'AudioSet Strong': 'https://research.google.com/audioset/download_strong.html',
    'MUSAN': 'https://www.openslr.org/17',
    'LibriSpeech': 'https://www.openslr.org/12',
    'FMA': 'https://raw.githubusercontent.com/mdeff/fma/master/README.md',
}


def main():
    results = []
    for dataset, url in PROBES.items():
        row = dict(dataset=dataset, url=url, checked_utc=datetime.now(timezone.utc).isoformat(), range_requested='bytes=0-1023')
        try:
            with requests.get(url, headers={'Range':'bytes=0-1023'}, stream=True, timeout=35) as response:
                row.update(status=response.status_code, final_url=response.url,
                           content_range=response.headers.get('Content-Range'), content_length=response.headers.get('Content-Length'),
                           received_prefix_bytes=len(next(response.iter_content(1024),b'')))
        except requests.RequestException as error:
            row['error'] = str(error)
        results.append(row)
    (HERE / 'availability.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    for dataset, url in DOCS.items():
        response = requests.get(url,timeout=60)
        response.raise_for_status()
        (HERE / 'sources' / (dataset.replace(' ','-') + '-publisher.txt')).write_bytes(response.content)
    response = requests.get('https://www.openslr.org/resources/12/md5sum.txt',timeout=60)
    response.raise_for_status()
    (HERE / 'sources/librispeech-md5sum.txt').write_bytes(response.content)
    print(results)


if __name__ == '__main__':
    main()
