"""Restore byte-exact compact source annotations without overwriting local files."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    container = json.loads((HERE / 'sources/text-artifacts.json').read_text(encoding='utf-8'))
    additional = HERE / 'sources/additional-text-artifacts.json'
    if additional.exists():
        container.update(json.loads(additional.read_text(encoding='utf-8')))
    for name, item in container.items():
        path = (HERE / 'sources' / name).resolve()
        assert path.is_relative_to(HERE / 'sources')
        raw = gzip.decompress(base64.b64decode(item['gzip_base64']))
        assert hashlib.sha256(raw).hexdigest() == item['sha256']
        if path.exists():
            assert path.read_bytes() == raw
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(raw)
    print('Source annotation files verified:', len(container))


if __name__ == '__main__':
    main()
