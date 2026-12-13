"""Compact JSON layout and lock final delivery artifacts; never touch audio."""
import json
import re
from core import HERE, read, sha, write


def main():
    if (HERE / 'SHA256.json').exists():
        raise SystemExit('Delivery is locked; verify.py checks existing checksums')
    for path in HERE.glob('*'):
        if path.is_file() and path.suffix in ('.py', '.md', '.txt', '.xml') and path.name != 'ESC50-LICENSE.txt':
            path.write_text(path.read_text(encoding='utf-8'), encoding='utf-8', newline='\n')
    for path in sorted(HERE.glob('*.json')):
        value = read(path)
        if path.name == 'historical-sources.json':
            indexes = {row['path']: index for index, row in enumerate(value['evidence'])}
            for row in value['sources']:
                row['evidence'] = [indexes[item] if isinstance(item, str) else item for item in row['evidence']]
            value['evidence_reference'] = 'sources[].evidence contains zero-based indices into evidence[]; inventories are conservative exclusions, not measured-use assertions'
        formatted = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
        formatted = re.sub(r'\[\s*"(?:Positive|Negative|Unknown)"(?:,\s*"(?:Positive|Negative|Unknown)")*\s*\]',
                           lambda match: json.dumps(json.loads(match[0]), separators=(',', ':')), formatted)
        path.write_text(formatted + '\n', encoding='utf-8', newline='\n')
    files = [path for path in HERE.rglob('*') if path.is_file() and not {'audio', 'cache', 'local-review', 'deps', '__pycache__', '.pytest_cache'}.intersection(path.relative_to(HERE).parts)]
    write(HERE / 'SHA256.json', {path.relative_to(HERE).as_posix(): sha(path) for path in sorted(files)})
    print('Locked delivery files:', len(files))


if __name__ == '__main__':
    main()
