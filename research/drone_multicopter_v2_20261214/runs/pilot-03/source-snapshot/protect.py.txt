"""Record and verify assets that this isolated research must never modify."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_v2_20261214.core import digest, save


def snapshot():
    paths = set()
    for folder in ('src', 'vendor', 'scripts'):
        paths.update((ROOT/folder).rglob('*.py'))
    paths.add(ROOT/'models/registry.json')
    paths.add(ROOT/'models/yamnet-reference.h5')
    for folder in ('models', 'research/yamnet_extended/models', 'research/drone_multicopter_20261213/runs'):
        paths.update((ROOT/folder).rglob('*.tflite'))
    for folder in ('research/drone_multicopter_20261213', 'research/drone_review_intake_20261213',
                   'research/drone_manual_review_20261213'):
        paths.update(p for p in (ROOT/folder).rglob('*') if p.is_file()
                     and p.suffix in ('.py','.json','.md','.csv') and 'local-review' not in p.parts)
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(paths) if p.is_file()}


if __name__ == '__main__':
    path = HERE/'protected-before.json'
    if '--verify' in sys.argv:
        expected = json.loads(path.read_text())
        differences = [p for p, sha in expected.items() if digest(ROOT/p) != sha]
        save(HERE/'preservation-verification.json', dict(files=len(expected), differences=differences))
        if differences:
            raise ValueError(differences)
    elif path.exists():
        raise FileExistsError('Initial protection snapshot already exists')
    else:
        save(path,snapshot())
