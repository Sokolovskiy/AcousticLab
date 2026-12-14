"""Record immutable upstream revisions and local runtime dispatch evidence."""
import hashlib
import json
from pathlib import Path
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
LOCAL=ROOT/'research/esp32s3_benchmark_20261212/firmware/managed_components'

def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'AcousticLab-runtime-diagnostics'}),timeout=45) as response:
        return response.read()

def main():
    out=HERE/'source-review'; out.mkdir(exist_ok=False)
    repos=['espressif/esp-dl','espressif/esp-nn','espressif/esp-tflite-micro','tensorflow/tflite-micro','ARM-software/CMSIS-NN']
    rows=[]
    def inspect(repo):
        data=json.loads(fetch('https://api.github.com/repos/'+repo+'/commits/HEAD'))
        return dict(repository=repo,commit=data['sha'],commit_date=data['commit']['committer']['date'],url='https://github.com/'+repo+'/commit/'+data['sha'])
    with ThreadPoolExecutor(max_workers=5) as pool: rows=list(pool.map(inspect,repos))
    (out/'upstream-revisions.json').write_text(json.dumps(rows,indent=2))
    files=[('tensorflow/tensorflow','v2.15.1','tensorflow/lite/kernels/internal/reference/integer_ops/conv.h'),('tensorflow/tensorflow','v2.15.1','tensorflow/lite/kernels/internal/common.cc'),('tensorflow/tensorflow','v2.15.1','tensorflow/lite/kernels/activations.cc')]
    snapshots=[]
    for repo,ref,path in files:
        url=f'https://raw.githubusercontent.com/{repo}/{ref}/{path}'; data=fetch(url)
        dest=out/('tf215-'+Path(path).name); dest.write_text('\n'.join(line.rstrip() for line in data.decode().splitlines())+'\n',encoding='utf-8',newline='\n')
        snapshots.append(dict(url=url,path=str(dest.relative_to(HERE)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),upstream_raw_sha256=hashlib.sha256(data).hexdigest(),normalization='Trailing whitespace removed; LF line endings',license='Apache-2.0; original file headers retained'))
    for repo in rows:
        path='operator_support_state.md' if repo['repository']=='espressif/esp-dl' else 'README.md'
        url=f'https://raw.githubusercontent.com/{repo["repository"]}/{repo["commit"]}/{path}'
        data=fetch(url); dest=out/(repo['repository'].replace('/','-')+'-'+Path(path).name); dest.write_text('\n'.join(line.rstrip() for line in data.decode().splitlines())+'\n',encoding='utf-8',newline='\n')
        snapshots.append(dict(url=url,path=str(dest.relative_to(HERE)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),upstream_raw_sha256=hashlib.sha256(data).hexdigest(),normalization='Trailing whitespace removed; LF line endings',purpose='Versioned runtime documentation evidence'))
    evidence=[]
    for relative in ['espressif__esp-tflite-micro/CMakeLists.txt','espressif__esp-tflite-micro/tensorflow/lite/micro/kernels/esp_nn/conv.cc','espressif__esp-tflite-micro/tensorflow/lite/micro/kernels/esp_nn/depthwise_conv.cc','espressif__esp-tflite-micro/tensorflow/lite/micro/kernels/esp_nn/fully_connected.cc','espressif__esp-tflite-micro/tensorflow/lite/micro/kernels/reduce_common.cc','espressif__esp-tflite-micro/tensorflow/lite/micro/kernels/logistic_common.cc','espressif__esp-tflite-micro/tensorflow/lite/micro/kernels/internal/common.cc']:
        path=LOCAL/relative; data=path.read_bytes()
        evidence.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(data).hexdigest(),lines=[dict(line=i,text=line) for i,line in enumerate(data.decode().splitlines(),1) if any(s in line for s in ['kTfLiteInt16','int64_t','ESP_NN','reference_integer_ops::','EvalIntegerMean<int16_t>'])]))
    planner=LOCAL/'espressif__esp-tflite-micro/tensorflow/lite/micro/micro_allocation_info.cc'
    data=planner.read_bytes()
    evidence.append(dict(path=planner.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(data).hexdigest(),lines=[dict(line=i,text=line) for i,line in enumerate(data.decode().splitlines(),1) if 247<=i<=293]))
    old=json.loads((ROOT/'research/esp32s3_stage1_20261214/operator-audit.json').read_text())
    old={row['path'].replace(chr(92),'/'):row['sha256'] for row in old['files']}
    matched=[]
    for row in evidence:
        key=row['path'].replace(chr(92),'/')
        if key in old:
            assert old[key]==row['sha256']
            matched.append(key)
    (out/'manifest.json').write_text(json.dumps(dict(checked_date='2026-12-14',upstream=rows,snapshots=snapshots,local_dispatch=evidence,stage1_matching_source_hashes=matched),indent=2))

if __name__=='__main__': main()
