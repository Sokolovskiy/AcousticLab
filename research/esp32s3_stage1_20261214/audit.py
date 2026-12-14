"""Record source-level operator evidence from the exact local TFLM dependency."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
firmware = ROOT / 'research/esp32s3_benchmark_20261212/firmware'
component = firmware / 'managed_components/espressif__esp-tflite-micro'
names = ['CMakeLists.txt', 'Kconfig', 'idf_component.yml']
names += ['tensorflow/lite/micro/kernels/'+name+'.cc' for name in (
    'shape', 'strided_slice', 'pack', 'reshape', 'reduce_common', 'conv_common',
    'depthwise_conv_common', 'fully_connected_common', 'logistic_common',
    'esp_nn/conv', 'esp_nn/depthwise_conv', 'esp_nn/fully_connected', 'esp_nn/reduce', 'esp_nn/logistic')]
records = []
for name in names:
    path = component / name
    records.append(dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        evidence=[dict(line=i+1, text=line.strip()) for i, line in enumerate(path.read_text(encoding='utf-8').splitlines())
                  if any(token in line for token in ('kTfLiteInt16', 'reference_integer_ops::', 'reference_ops::', 'esp_nn_', 'kTfLiteInt64'))]))
with (HERE / 'operator-audit.json').open('x', encoding='utf-8') as stream:
    json.dump(dict(component='espressif/esp-tflite-micro', version='1.4.4', files=records,
                  interpretation='Source dispatch audit; no per-operator on-device profiler is installed'), stream, indent=2)
