"""Add an auditable inference contract to the compact INT8 release directory."""
import sys,json,math
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.models.manager import sha256
from src.models.base import load_labels

BUNDLE=ROOT/'models/yamnet-live-improved-int8'
OUT=ROOT/'reports/yamnet-int8-improved'


def main():
    import tensorflow as tf
    from tensorflow.lite.python import schema_py_generated as schema
    path=BUNDLE/'yamnet-google-verified-int8.tflite'
    manifest=json.loads(path.with_suffix('.json').read_text())
    deployment=json.loads((BUNDLE/'deployment.json').read_text())
    assert sha256(path)==manifest['sha256']==deployment['model_sha256']
    model=schema.Model.GetRootAsModel(path.read_bytes(),0);graph=model.Subgraphs(0)
    names={v:k for k,v in vars(schema.BuiltinOperator).items() if isinstance(v,int)}
    counts=Counter()
    for j in range(graph.OperatorsLength()):
        code=model.OperatorCodes(graph.Operators(j).OpcodeIndex())
        counts[(names[code.BuiltinCode()],code.Version())]+=1
    deployment['operators']=[dict(name=n,version=v,count=count) for (n,v),count in sorted(counts.items())]
    deployment['class_map_sha256']=sha256(BUNDLE/'yamnet_class_map.csv')
    deployment['raw_int8_manual_cutoff']=math.ceil(.3/deployment['output_quantization'][0]+deployment['output_quantization'][1])
    assert deployment['class_map_sha256']==sha256(ROOT/'models/yamnet_class_map.csv')
    labels=load_labels(BUNDLE/'yamnet_class_map.csv',521)
    calibrated=set(deployment['calibrated_mids'])
    mask=[int(c.mid in calibrated) for c in labels]
    input_scale,input_zero=deployment['input_quantization']
    output_scale,output_zero=deployment['output_quantization']
    header=['#pragma once','#include <cstdint>','#include <cstddef>','',
            '// Model/input/output contract only. No ESP32 arena or latency has been validated.',
            'namespace acousticlab {',
            'constexpr int kSampleRate = 16000;',
            'constexpr int kWindowSamples = 15600;',
            'constexpr int kHopSamples = 8000;',
            'constexpr int kInputElements = 96 * 64;',
            'constexpr int kOutputClasses = 521;',
            f'constexpr float kInputScale = {input_scale:.9g}f;',
            f'constexpr int kInputZeroPoint = {input_zero};',
            f'constexpr float kOutputScale = {output_scale:.9g}f;',
            f'constexpr int kOutputZeroPoint = {output_zero};',
            f"constexpr std::int8_t kValidatedCutoff = {deployment['raw_int8_cutoff']};",
            f"constexpr std::int8_t kManualCutoff = {deployment['raw_int8_manual_cutoff']};",
            f'constexpr char kModelSha256[] = "{manifest["sha256"]}";',
            'constexpr std::uint8_t kValidatedClasses[kOutputClasses] = {']
    for start in range(0,len(mask),32):header.append('  '+', '.join(map(str,mask[start:start+32]))+',')
    header+=['};','inline bool IsDetected(std::size_t class_index, std::int8_t raw_score) {',
             '  if (class_index >= static_cast<std::size_t>(kOutputClasses)) return false;',
             '  return raw_score >= (kValidatedClasses[class_index] ? kValidatedCutoff : kManualCutoff);',
             '}','}  // namespace acousticlab','']
    (BUNDLE/'inference_contract.h').write_text('\n'.join(header),encoding='utf-8')
    (BUNDLE/'deployment.json').write_text(json.dumps(deployment,indent=2),encoding='utf-8')
    summary=['# YAMNet live INT8 — ESP32-S3 N16R8 candidate','',
             f"Model: `{path.name}` · **{path.stat().st_size:,} bytes** · 521 original classes.",
             'Derived from original Google weights by BatchNorm folding, positive activation-channel '
             'rescaling and real-audio PTQ; no gradient training. The FP32 transformation is numerically checked.', '',
             'Input: int8 [1,96,64] log-magnitude mel; output: int8 [1,521] independent sigmoid scores. '
             'See `deployment.json` for all quantization parameters and the exact frontend.', '',
             f"Validation-selected threshold **{deployment['validated_threshold']:.3f}**, raw int8 cutoff "
             f"**{deployment['raw_int8_cutoff']}**, applies to {len(calibrated)} validated MIDs. "
             'Other classes have not been threshold-calibrated in this study; the contract uses a manual 0.3 cutoff for them.', '',
             '`inference_contract.h` contains numeric constants and a per-class threshold mask only. '
             'It is not a complete or board-tested firmware implementation. Audio frontend, TFLM arena, '
             'operator registration, capture buffering, ESP-NN parity and measured latency remain board work.', '',
             'Operators present in this file:', '']
    summary += [f"- {o['name']} v{o['version']} × {o['count']}" for o in deployment['operators']]
    summary += ['', 'Pretrained Google YAMNet weights: Apache-2.0; original source: '
                '[Google YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet). '
                'The audio calibration corpus is referenced by provenance hashes, and is not included in this bundle.', '']
    (BUNDLE/'README.md').write_text('\n'.join(summary),encoding='utf-8')
    files={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in BUNDLE.iterdir() if p.is_file() and p.name!='bundle-manifest.json'}
    (BUNDLE/'bundle-manifest.json').write_text(json.dumps(files,indent=2),encoding='utf-8')
    print(json.dumps(dict(model_bytes=path.stat().st_size,operators=deployment['operators']),indent=2))


if __name__=='__main__':main()
