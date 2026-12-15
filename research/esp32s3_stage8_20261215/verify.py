"""Verify sealed evidence, pinned inputs and excluded artifacts without rerunning measurements."""
import json
from pathlib import Path
from seal import HERE,ROOT,meta

def main():
    count=0
    for filename,root in [('evidence-manifest.json',HERE),('historical-inputs.json',ROOT)]:
        for name,expected in json.loads((HERE/filename).read_text()).items():
            assert meta(root/name)==expected,name
            count+=1
    for item in json.loads((HERE/'excluded-artifacts.json').read_text()):
        assert meta(ROOT/item['path'])=={key:item[key] for key in ['bytes','sha256']},item['path']
        count+=1
    print(json.dumps(dict(verified_files=count,all_sizes_and_sha256_match=True)))
if __name__=='__main__': main()
