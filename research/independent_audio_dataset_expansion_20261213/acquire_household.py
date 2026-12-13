"""Acquire nonmusical TUT home/residential recordings from official publishers."""
import hashlib
import json
import zipfile
from pathlib import Path

from acquire import HERE, SOURCES, fetch


def main():
    from source_texts import restore
    restore()
    records=[]
    for identifier in ('45759','996424'):
        record=json.loads((SOURCES/('tut2016-'+identifier+'.json')).read_text(encoding='utf-8'))
        for item in sorted(record['files'],key=lambda row:('audio' in row['key'],row['key'])):
            path=fetch(item['links']['self'],SOURCES/item['key'])
            assert hashlib.md5(path.read_bytes()).hexdigest()==item['checksum'].split(':')[-1]
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    if name.endswith('/'):
                        continue
                    target=SOURCES/'tut2016'/name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.exists():
                        target.write_bytes(archive.read(name))
                    if name.endswith('.wav'):
                        records.append(dict(dataset='TUT-SED2016',identifier=Path(name).stem,
                                            path=target.relative_to(HERE).as_posix(),source_url=item['links']['self'],
                                            archive_member=name,archive_name=item['key'],zenodo_record=identifier))
            print('Verified',item['key'],flush=True)
    (HERE/'acquired-household.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Acquired nonmusical recordings',len(records),flush=True)


if __name__=='__main__':
    main()
