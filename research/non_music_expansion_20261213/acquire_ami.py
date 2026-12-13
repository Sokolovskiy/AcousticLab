"""Acquire complete natural AMI conversations with transitive speaker provenance."""
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'research/independent_audio_dataset_expansion_20261213'))
from build import group_components
from core import allocate, sha, write, read


def main():
    sources = HERE / 'sources'
    sources.mkdir(exist_ok=True)
    (HERE / 'audio').mkdir(exist_ok=True)
    url = 'https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip'
    archive_path = sources / Path(url).name
    if not archive_path.exists():
        response = requests.get(url, timeout=180)
        response.raise_for_status()
        archive_path.write_bytes(response.content)
    with zipfile.ZipFile(archive_path) as archive:
        metadata = archive.read('corpusResources/meetings.xml')
        meetings = ET.fromstring(metadata)
        rows = [dict(metadata=dict(meeting.attrib), speakers=[dict(s.attrib) for s in meeting],
                     group_keys=['ami:meeting:' + meeting.attrib['observation']] +
                     ['ami:speaker:' + speaker.attrib['global_name'] for speaker in meeting]) for meeting in meetings]
        group_components(rows)
        candidates = {}
        for row in rows:
            if row['metadata']['type'] != 'nonscenario':
                continue
            group = row['related_group']
            previous = candidates.get(group)
            key = lambda item: (float(item['metadata']['duration']), item['metadata']['observation'])
            if previous is None or key(row) < key(previous):
                candidates[group] = row
        selected = list(candidates.values())
        for row in selected:
            row['source_category'] = 'natural conversation'
        allocate(selected)
        for name, raw in [('ami-meetings.xml', metadata), ('ami-LICENCE.txt', archive.read('LICENCE.txt')),
                          ('ami-README.txt', archive.read('00README_MANUAL.txt'))]:
            target = sources / name
            if target.exists():
                assert target.read_bytes() == raw
            else:
                target.write_bytes(raw)
        (sources / 'ami').mkdir(exist_ok=True)
        for row in selected:
            identifier = row['metadata']['observation']
            row['annotation_files'] = []
            for speaker in row['speakers']:
                agent = speaker['nxt_agent']
                for kind in ('segments', 'words'):
                    member = f'{kind}/{identifier}.{agent}.{kind}.xml'
                    raw = archive.read(member)
                    destination = sources / 'ami' / Path(member).name
                    if destination.exists():
                        assert destination.read_bytes() == raw
                    else:
                        destination.write_bytes(raw)
                    row['annotation_files'].append(destination.relative_to(HERE).as_posix())
            row['source_url'] = f'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{identifier}/audio/{identifier}.Mix-Headset.wav'
            target = HERE / 'audio' / f'ami-{identifier}.wav'
            if not target.exists():
                temporary = target.with_suffix('.wav.tmp')
                with requests.get(row['source_url'], timeout=180, stream=True) as response:
                    response.raise_for_status()
                    with temporary.open('wb') as stream:
                        for block in response.iter_content(1024 * 1024):
                            stream.write(block)
                temporary.rename(target)
            row.update(path=target.relative_to(HERE).as_posix(), sha256=sha(target), bytes=target.stat().st_size)
            print('AMI acquired', identifier, row['split'], row['bytes'], flush=True)
    output = dict(annotation_archive_url=url, annotation_archive_sha256=sha(archive_path),
                  all_meeting_groups=[dict(meeting=row['metadata']['observation'], group=row['related_group'],
                                           speakers=[s['global_name'] for s in row['speakers']]) for row in rows],
                  records=selected)
    target = HERE / 'ami-acquired.json'
    if target.exists():
        assert read(target) == output
    else:
        write(target, output)


if __name__ == '__main__':
    main()
