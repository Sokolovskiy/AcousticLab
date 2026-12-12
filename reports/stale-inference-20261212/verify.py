"""Verify protected artifacts and registered models; record reproducible output hashes."""
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

before = json.loads((HERE/'protected-before.json').read_text())
intentional = {'tests/test_baseline_recovery.py'}
verified = []
for name, expected in before.items():
    path = ROOT/name
    if name in intentional:
        original = subprocess.check_output(['git', 'show', '64cd6a5f8cce066d76debe2a2b28580568ce2152:'+name], cwd=ROOT)
        assert hashlib.sha256(original).hexdigest() == expected, name
        continue
    assert digest(path) == expected, name
    verified.append(name)
models = json.loads((ROOT/'models/registry.json').read_text())['models']
for row in models:
    assert digest(ROOT/row['model_path']) == row['sha256'], row['model_id']
changed = ['src/audio.py', 'src/engine.py', 'src/models/base.py', 'src/ui/main_window.py',
           'src/ui/widgets.py', 'tests/test_baseline_recovery.py',
           'tests/test_stale_inference.py', 'tests/stale-inference-reference.json']
result = dict(passed=True, initial_head='64cd6a5f8cce066d76debe2a2b28580568ce2152',
    protected_unchanged=len(verified), research_unchanged=sum(p.startswith('research/') for p in verified),
    registered_models_verified=len(models), intentional_protected_changes=sorted(intentional),
    source_sha256={p:digest(ROOT/p) for p in changed},
    python=sys.version, platform=platform.platform())
(HERE/'integrity.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
outputs = {p.name:digest(p) for p in HERE.iterdir() if p.is_file() and p.name != 'output-sha256.json'}
(HERE/'output-sha256.json').write_text(json.dumps(outputs, indent=2)+'\n', encoding='utf-8')
print(json.dumps(result, indent=2))
