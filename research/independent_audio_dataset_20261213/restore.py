"""Restore pinned original audio bytes without touching frozen metadata."""
import urllib.request
from core import HERE, read, sha


def main():
    for row in read(HERE / 'dataset-manifest.json')['records']:
        path = HERE / row['path']
        if not path.resolve().is_relative_to((HERE / 'audio').resolve()):
            raise ValueError('Invalid audio destination')
        if path.exists():
            assert sha(path) == row['sha256'], path
            continue
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_suffix('.tmp')
        with urllib.request.urlopen(row['source_url'], timeout=60) as response, temporary.open('xb') as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
        assert sha(temporary) == row['sha256'], temporary
        temporary.rename(path)
    print('Original corpus bytes restored and verified')


if __name__ == '__main__':
    main()
