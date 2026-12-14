"""Create a canonical text transcript while preserving exact original UART bytes."""
import argparse
import hashlib
import json
from pathlib import Path

parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
source=args.run/'device.txt';target=args.run/'device-transcript.txt';manifest=args.run/'transcript-manifest.json'
if target.exists() or manifest.exists(): raise FileExistsError('Use a new transcript output; preserve completed evidence')
raw=source.read_bytes()
canonical='\n'.join(line.rstrip() for line in raw.decode('utf-8',errors='replace').splitlines()).rstrip()+'\n'
target.write_text(canonical,encoding='utf-8',newline='\n')
def events(text): return [json.loads(line[6:]) for line in text.splitlines() if line.startswith('BENCH ')]
assert events(raw.decode('utf-8',errors='replace'))==events(canonical)
note=dict(original='device.txt',original_sha256=hashlib.sha256(raw).hexdigest(),canonical_transcript='device-transcript.txt',canonical_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),normalization='Only line endings and trailing whitespace; raw UART file retained unchanged. BENCH JSON data unchanged.',reason='ESP-IDF boot banner contains trailing spaces; do not alter original physical observations or relax Git checks.')
manifest.write_text(json.dumps(note,indent=2)+'\n',encoding='utf-8',newline='\n')
