"""Verify frozen measurement inputs and final delivery, including newline provenance."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for manifest in ('SHA256.json', 'delivery-SHA256.json'):
    locked = json.loads((HERE / manifest).read_text(encoding='utf-8'))
    for name, expected in locked.items():
        if manifest == 'SHA256.json' and name == 'src/ui/main_window.py':
            content = (HERE / 'measurement-main_window.py.txt').read_bytes().replace(b'\n', b'\r\n')
        else:
            content = (ROOT / name).read_bytes()
        assert hashlib.sha256(content).hexdigest() == expected, (manifest, name)
    print(manifest, len(locked), 'verified')
