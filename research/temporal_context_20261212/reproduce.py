"""Run the same experiment in a new output parent without overwriting evidence."""
import importlib
import shutil
import sys
from pathlib import Path
import study


def main():
    stage=sys.argv[1]
    destination=Path(sys.argv[2]).resolve()
    if stage=='prepare':
        destination.mkdir(parents=True,exist_ok=False)
        for path in Path(__file__).parent.glob('*.py'):
            shutil.copy2(path,destination/path.name)
    elif not destination.is_dir():
        raise ValueError('Prepare a new output parent first')
    study.HERE=destination
    if stage in ('prepare','run'):
        getattr(study,stage)()
    elif stage=='padding-prepare':
        importlib.import_module('padding').prepare()
    elif stage=='padding':
        importlib.import_module('padding').run()
    else:
        importlib.import_module(stage).main()


if __name__=='__main__':main()
