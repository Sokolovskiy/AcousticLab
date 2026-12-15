"""Record toolchain and source provenance without executing models."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IDF = Path('C:/esp/v6.1/esp-idf')


def command(*args):
    return subprocess.check_output(args, text=True).strip()


if __name__ == '__main__':
    headers = ['components/esp_driver_i2s/include/driver/i2s_std.h',
               'components/esp_driver_i2s/include/driver/i2s_common.h',
               'components/esp_hal_i2s/esp32s3/include/hal/i2s_ll.h',
               'components/esp_rom/include/esp_rom_crc.h']
    data = dict(initial_head='dd42cd7bdcf8f927821d948e3943ce28377c05fa',
                initial_branch='main', initial_tree_clean=True,
                stage8_final_commit=command('git', 'show', '-s', '--format=%H %s', 'dd42cd7'),
                idf_path=str(IDF), idf_commit=command('git', '-C', str(IDF), 'rev-parse', 'HEAD'),
                idf_status=command('git', '-C', str(IDF), 'status', '--porcelain'),
                python_capture=sys.version,
                python_analysis=command(str(ROOT/'.venv/Scripts/python.exe'), '--version'),
                board='ESP32-S3-WROOM-1 N16R8; physically connected COM42 CH343',
                headers={name:hashlib.sha256((IDF/name).read_bytes()).hexdigest() for name in headers},
                pins=dict(bclk=4, ws=5, din=6, lr='GND', vdd='3V3'),
                controlled_acoustic_tests='Deferred by user; only uncontrolled automatic captures authorized now',
                restrictions=dict(production_models_changed=False, stage8_frontend_integrated=False,
                                  lora=False, agc=False, noise_suppression=False, gain=False,
                                  final_holdout_used=False),
                deviation='Initial inherited regression runner inadvertently completed Stage 6 desktop FP64 network forward test; logged, runner replaced with model-free selection; no model/configuration changes')
    (HERE/'provenance.json').write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')
