"""Archive pinned upstream kernel sources for a static type-support audit."""
import hashlib
import json
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
OUT = HERE / 'upstream-tflm'


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'AcousticLab-research'}),timeout=45) as response:
        return response.read()


def main():
    OUT.mkdir(exist_ok=False)
    commit = json.loads(get('https://api.github.com/repos/tensorflow/tflite-micro/commits/main'))
    revision = commit['sha']
    (OUT/'commit.json').write_text(json.dumps(commit,indent=2),encoding='utf-8')
    names = ['conv.cc','conv_common.cc','depthwise_conv.cc','depthwise_conv_common.cc',
             'fully_connected.cc','fully_connected_common.cc','logistic.cc','logistic_common.cc',
             'reduce.cc','reduce_common.cc','reshape.cc','dequantize.cc','dequantize_common.cc',
             'micro_ops.h']
    def save(name):
        path = f'tensorflow/lite/micro/kernels/{name}'
        url = f'https://raw.githubusercontent.com/tensorflow/tflite-micro/{revision}/{path}'
        try:
            data = get(url)
            (OUT/name).write_bytes(data)
            return dict(file=name,url=url,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
        except Exception as error:
            return dict(file=name,url=url,error=str(error))
    with ThreadPoolExecutor(max_workers=5) as pool:
        files=list(pool.map(save,names))
    (OUT/'manifest.json').write_text(json.dumps(dict(revision=revision,files=files,
        scope='Static upstream reference kernel review only; no compiled TFLM or ESP32 validation'),indent=2),encoding='utf-8')
    print(revision)


if __name__ == '__main__':
    main()
