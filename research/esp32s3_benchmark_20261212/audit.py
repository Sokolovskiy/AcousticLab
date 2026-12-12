"""Archive source evidence from the exact managed component used by the build."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE/'source-audit')
    args = ap.parse_args()
    args.out.mkdir(exist_ok=False)
    root = HERE/'firmware/managed_components/espressif__esp-tflite-micro'
    names = ['CMakeLists.txt', 'Kconfig', 'idf_component.yml']
    kernel_names = ['dequantize.cc', 'dequantize_common.cc', 'reshape.cc', 'reshape_common.cc',
        'shape.cc', 'strided_slice.cc', 'strided_slice_common.cc', 'pack.cc', 'reduce_common.cc',
        'conv_common.cc', 'depthwise_conv_common.cc', 'fully_connected_common.cc',
        'logistic_common.cc', 'esp_nn/conv.cc', 'esp_nn/depthwise_conv.cc',
        'esp_nn/fully_connected.cc', 'esp_nn/reduce.cc', 'esp_nn/logistic.cc']
    names += ['tensorflow/lite/micro/kernels/'+n for n in kernel_names]
    records = []
    for name in names:
        source = root/name
        destination = args.out/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        lines = source.read_text(encoding='utf-8').splitlines()
        evidence = [dict(line=i+1, text=line.strip()) for i,line in enumerate(lines)
                    if any(token in line for token in ('kTfLiteFloat16', 'kTfLiteFloat32', 'kTfLiteInt8',
                        'kTfLiteInt16', 'kTfLiteInt32', 'kTfLiteInt64', 'not supported', 'TF_LITE_ENSURE'))]
        records.append(dict(file=name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(), evidence=evidence))
    # These are source-review conclusions, not an execution claim.
    conclusions = dict(
        Original_FP32='No type blocker identified in reviewed kernels; AllocateTensors/Invoke untested on target.',
        FP16='Unsupported: DEQUANTIZE Prepare rejects FLOAT16; Eval has no FLOAT16 branch.',
        Improved_PTQ_INT8='No type blocker identified in reviewed kernels; AllocateTensors/Invoke untested on target.',
        INT16x8='INT16 activation/INT8 weight paths exist, including INT64 bias; target execution untested.',
        QAT_trained_INT8='Additional SHAPE/STRIDED_SLICE/PACK are registered; shape/type review only, target execution untested.')
    (args.out/'audit.json').write_text(json.dumps(dict(component='espressif/esp-tflite-micro',
        version='1.4.4', files=records, conclusions=conclusions), indent=2), encoding='utf-8')
    shutil.copyfile(HERE/'firmware/dependencies.lock', args.out/'dependencies.lock')

if __name__ == '__main__':
    main()
