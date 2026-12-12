"""Pinned live-calibrated YAMNet INT8 release used by the desktop application."""
from pathlib import Path
import shutil
from src.config import ROOT
from src.models.manager import sha256
from src.models.yamnet import YamnetAdapter

DIRECTORY='yamnet-live-improved-int8'
MODEL='yamnet-google-verified-int8.tflite'
MODEL_SHA256='96c61c5f144e449728843b89141e318e2749c6b96addf4621704abb9f38c38f4'
FILES=(MODEL,'yamnet-google-verified-int8.json','yamnet_class_map.csv')


def improved_available(cache):
    return any(all((folder/name).is_file() for name in FILES)
               for folder in (Path(cache)/DIRECTORY,ROOT/'models'/DIRECTORY))


def ensure_improved_cache(cache):
    source=ROOT/'models'/DIRECTORY
    target=Path(cache)/DIRECTORY
    if target.resolve()!=source.resolve():
        if not all((source/name).is_file() for name in FILES):
            raise FileNotFoundError(f'Missing improved INT8 release: {source}')
        if sha256(source/MODEL)!=MODEL_SHA256:
            raise ValueError('Improved INT8 release checksum mismatch')
        target.mkdir(parents=True,exist_ok=True)
        for name in FILES:
            if not (target/name).exists() or sha256(target/name)!=sha256(source/name):
                pending=target/(name+'.pending')
                shutil.copy2(source/name,pending)
                pending.replace(target/name)
    if not all((target/name).is_file() for name in FILES):
        raise FileNotFoundError(f'Missing improved INT8 model files: {target}')
    if sha256(target/MODEL)!=MODEL_SHA256:
        raise ValueError('Improved INT8 model checksum mismatch')
    return target


class ImprovedYamnetAdapter(YamnetAdapter):
    name='YAMNet INT8'

    def __init__(self,cache,threads=2):
        directory=ensure_improved_cache(cache)
        super().__init__(directory,threads=threads,variant='verified')
        self.metadata.update(variant='improved',sha256=MODEL_SHA256,
                             model_path=str(directory/MODEL),recommended_live_threshold=.085)
