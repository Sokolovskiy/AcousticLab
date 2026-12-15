"""Record exact experiment sources and environment without touching previous stages."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def command(*args):
    return subprocess.check_output(args,cwd=ROOT,text=True,encoding='utf-8').strip()

def main():
    paths={'esp-idf':Path('C:/esp/v6.1/esp-idf'),'esp-dl':ROOT/'research/esp32s3_stage3_20261214/deps/esp-dl'}
    sources={name:dict(path=str(path),head=command('git','-C',str(path),'rev-parse','HEAD'),tracked_status=command('git','-C',str(path),'status','--short','--untracked-files=no')) for name,path in paths.items()}
    dl=paths['esp-dl']/'esp-dl/audio'
    reviewed={str(p.relative_to(paths['esp-dl'])):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dl.rglob('*')) if p.is_file()}
    data=dict(initial_head='f8ee58c7b247f1681fca67ef8f4d15e331bf3d19',initial_branch=command('git','branch','--show-current'),initial_tree_clean=True,stage7_final_commit=command('git','show','-s','--format=%H %s','f8ee58c'),sources=sources,esp_dl_audio_reviewed_files=reviewed,esp_dsp_version='1.8.2',esp_dsp_registry_hash='ed9ac175b14e0414399a2b33c525579414b5bad19a2a67b12ea212def96f9a98',idf_python=sys.version,board='ESP32-S3 N16R8 revision 0.2',port='COM42',cpu_mhz=240,physical_resets='three RTS/EN hardware resets; no power cycle',console='boot 115200; application explicitly switches UART0 to 921600 before READY',restricted_resources_accessed=False,energy_measured=False,references=['https://github.com/tensorflow/models/tree/master/research/audioset/yamnet','https://github.com/espressif/esp-dsp/tree/v1.8.2','https://raw.githubusercontent.com/espressif/esp-dsp/v1.8.2/idf_component.yml','https://github.com/espressif/esp-dl/tree/e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a/esp-dl/audio'])
    (HERE/'provenance.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
if __name__=='__main__': main()
