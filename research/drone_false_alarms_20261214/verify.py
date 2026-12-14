"""Verify frozen inputs, production preservation and inventoried artifact bytes."""
import argparse
from pathlib import Path
import sys

LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[1]
sys.path.insert(0,str(ROOT))
from research.drone_false_alarms_20261214.study import read, digest, check_lock


def verify(all_compact=False):
    check_lock()
    expected=read(LAB/'initial-state.json')['protected_sha256']
    for path,sha in expected.items():
        assert digest(ROOT/path)==sha,path
    for path,sha in read(LAB/'runs/run-02/analysis/code-lock.json').items():
        assert digest(LAB/path)==sha,path
    inventory=read(LAB/'excluded-artifacts.json')
    for item in inventory:
        path=ROOT/item['path']
        assert path.stat().st_size==item['bytes'],str(path)
        assert digest(path)==item['sha256'],str(path)
    for value in (.01,.1,1.):
        item=read(LAB/f'runs/run-02/C-{value:g}/preservation.json')
        assert item['backbone_constants_bitwise_equal'] and item['initial_521_columns_bitwise_equal']
        assert item['outputs_max_abs_error']<=1e-5
    if all_compact:
        for path,sha in read(LAB/'SHA256.json').items():
            assert digest(ROOT/path)==sha,path
    print(f'PASS: locked inputs, {len(expected)} protected files, {len(inventory)} large artifacts, 3 candidate preservation checks; compact hashes={all_compact}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    verify(parser.parse_args().all)
