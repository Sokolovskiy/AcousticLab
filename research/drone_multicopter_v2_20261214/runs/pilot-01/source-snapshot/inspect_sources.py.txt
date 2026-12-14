"""Capture primary source metadata without inferring permission from accessibility."""
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def main():
    save(HERE / 'initial-state.json', dict(
        head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        initial_worktree_clean=True, python=sys.version,
        packages={d.metadata['Name']: d.version for d in importlib.metadata.distributions()}))
    urls = {
        'itu-record.json': 'https://zenodo.org/api/records/22682339',
        '15190811-record.json': 'https://zenodo.org/api/records/15190811',
        '15391924-record.json': 'https://zenodo.org/api/records/15391924',
        '17525810-record.json': 'https://zenodo.org/api/records/17525810',
        'itu-hf.json': 'https://huggingface.co/api/datasets/imm61/itu-aris-lab-acoustic-drone-dataset',
        'itu-README.txt': 'https://huggingface.co/datasets/imm61/itu-aris-lab-acoustic-drone-dataset/raw/main/README.md',
        'nasa-record.json': 'https://data.nasa.gov/api/3/action/package_show?id=small-uas-flyover-acoustics-data',
        'esc50-README.txt': 'https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/README.md',
    }
    log = []
    for name, url in urls.items():
        try:
            response = requests.get(url, timeout=(15, 45))
            response.raise_for_status()
            path = HERE / 'sources' / name
            path.parent.mkdir(exist_ok=True)
            with path.open('xb') as stream:
                stream.write(response.content)
            log.append(dict(url=url, status=response.status_code, path=name))
            print(name, len(response.content), flush=True)
        except requests.RequestException as error:
            log.append(dict(url=url, error=str(error)))
    save(HERE / 'source-access.json', log)


if __name__ == '__main__':
    main()
