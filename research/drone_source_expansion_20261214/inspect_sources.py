"""Capture primary permissions and session documentation before dataset selection."""
import concurrent.futures
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            result.update(block)
    return result.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def fetch(name, url):
    try:
        response = requests.get(url, timeout=(12, 30))
        path = HERE/'private/pages'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        result = dict(url=url,status=response.status_code,final_url=response.url,
                      path=path.relative_to(HERE).as_posix(),bytes=len(response.content),sha256=sha(path))
        if response.ok and 'json' in response.headers.get('Content-Type',''):
            save(HERE/'sources'/(name+'.json'),response.json())
        return result
    except requests.RequestException as error:
        return dict(url=url,error=str(error))


def main():
    save(HERE/'initial-state.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
         initial_worktree_clean=True,python=sys.version,
         packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}))
    targets = [
        ('tinyhawk.html','https://freesound.org/people/Sadiquecat/sounds/677833/'),
        ('qubodup-pack.html','https://freesound.org/people/qubodup/packs/11938/'),
        ('wsu.html','https://research-data.westernsydney.edu.au/published/1f8cceb0801b11f189a547c836cf5bee/'),
        ('wsu-doi.html','https://doi.org/10.26183/07nm-4p35'),
        ('svanstrom-repo','https://api.github.com/repos/DroneDetectionThesis/Drone-detection-dataset'),
        ('charleston-repo','https://api.github.com/repos/mackenzie-jane/drone-visualization'),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda entry:fetch(*entry),targets))
    save(HERE/'primary-access.json',results)
    for result in results:
        print({k:v for k,v in result.items() if k not in ('sha256','path')},flush=True)


if __name__=='__main__':
    main()
