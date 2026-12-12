"""Independently recount saved predictions and inspect every exported subgraph."""
import argparse
import csv
import json
import hashlib
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
from run_experiment import tf, read_json, sha256

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    out = HERE / 'runs' / args.run_name
    assert not (out / 'verification.json').exists()
    plan = read_json(out / 'plan.json')
    source_script = HERE / 'run_experiment.py'
    assert sha256(source_script) == plan['script_sha256']
    assert sha256(source_script) == read_json(out / 'completion.json')['script_sha256']
    evaluation = read_json(out / 'evaluation.json')
    training = read_json(out / 'training-result.json')
    history = read_json(out / 'training-history.json')
    integrity = read_json(out / 'integrity-result.json')
    assert read_json(out / 'completion.json')['completed']
    assert integrity['unchanged']
    assert read_json(out / 'integrity-before.json') == read_json(out / 'integrity-after.json')
    assert training['optimizer_steps'] == 3 * len(plan['groups']['train'])
    assert training['bn_unchanged'] and training['bn_tensors'] > 0
    assert training['trainable_tensors_changed'] > 0
    selected = min(history[1:], key=lambda r: (r['validation_objective'], r['epoch']))
    assert selected['epoch'] == training['selected_epoch']
    assert sha256(out / f"epoch-{selected['epoch']}.weights.h5") == training['selected_checkpoint_sha256']
    root = HERE.parents[1]
    fsd = root / 'models/validation/fsd50k'
    official = read_json(root / 'reports/fsd50k-thresholds/validation-plan.json')['official_directory']
    central = (fsd / 'dev-central-directory.bin').read_bytes()
    assert hashlib.sha256(central).hexdigest() == official['central_directory_sha256']
    entries, offset = {}, 0
    while offset < len(central):
        fields = struct.unpack(zipfile.structCentralDir, central[offset:offset + 46])
        assert fields[0] == b'PK\x01\x02'
        name_len, extra_len, comment_len = fields[12:15]
        name = central[offset + 46:offset + 46 + name_len].decode('utf-8')
        entries[name] = (fields[9], fields[11])
        offset += 46 + name_len + extra_len + comment_len
    for r in plan['groups']['forgetting_guard']:
        raw = Path(r['path']).read_bytes()
        assert (zlib.crc32(raw), len(raw)) == entries['FSD50K.dev_audio/' + r['filename']]
        assert hashlib.sha256(raw).hexdigest() == r['sha256']
    from tensorflow.lite.python import schema_py_generated as schema
    audits = {}
    for path in out.glob('*.tflite'):
        model = schema.Model.GetRootAsModel(path.read_bytes(), 0)
        types = {v: k for k, v in vars(schema.TensorType).items() if isinstance(v, int)}
        ops = {v: k for k, v in vars(schema.BuiltinOperator).items() if isinstance(v, int)}
        tensor_types, operators = set(), set()
        for j in range(model.SubgraphsLength()):
            graph = model.Subgraphs(j)
            for i in range(graph.TensorsLength()):
                tensor_types.add(types[graph.Tensors(i).Type()])
            for i in range(graph.OperatorsLength()):
                code = model.OperatorCodes(graph.Operators(i).OpcodeIndex())
                operators.add(ops[code.BuiltinCode()])
                assert code.CustomCode() is None
            assert graph.Tensors(graph.Inputs(0)).Type() == schema.TensorType.INT8
            assert graph.Tensors(graph.Outputs(0)).Type() == schema.TensorType.INT8
            assert graph.Tensors(graph.Outputs(0)).ShapeAsNumpy().tolist() == [1, 521]
        assert tensor_types <= {'INT8', 'INT32', 'INT64', 'BOOL'}
        assert not operators & {'CUSTOM', 'DEQUANTIZE'}
        audits[path.name] = dict(subgraphs=model.SubgraphsLength(), tensor_types=sorted(tensor_types),
                                 operators=sorted(operators), sha256=sha256(path), no_float_fallback=True)
    predictions = []
    for split in evaluation:
        rows = plan['groups'][split]
        saved = np.load(out / f'{split}-clip-scores.npz')
        for name in saved.files:
            scores = saved[name]
            assert scores.shape == (len(rows), 521) and np.isfinite(scores).all()
            top1 = top5 = 0
            for i, r in enumerate(rows):
                # Python's stable sort provides an independent ranking implementation.
                rank = sorted(range(521), key=lambda k: (-float(scores[i, k]), k))
                hit1, hit5 = rank[0] in r['expected'], bool(set(rank[:5]) & set(r['expected']))
                top1 += hit1
                top5 += hit5
                predictions.append(dict(split=split, filename=r['filename'], source=r['src_file'],
                                        model=name, expected='|'.join(map(str, r['expected'])),
                                        predicted_top5='|'.join(map(str, rank[:5])), top1_hit=hit1, top5_hit=hit5))
            assert top1 == evaluation[split]['models'][name]['top1']
            assert top5 == evaluation[split]['models'][name]['top5']
            mae = float(np.abs(scores - saved['Original_FP32']).mean())
            assert abs(mae - evaluation[split]['models'][name]['numerical']['all_classes_mae']) < 1e-8
    with (out / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    result = dict(passed=True, graphs=audits, classification_and_mae_recounted=True,
                  fsd_guard_original_zip_crc_and_size_verified=True,
                  validation_only_checkpoint_selection=True, optimizer_steps=training['optimizer_steps'],
                  protected_files=integrity['files'], protected_files_unchanged=True)
    (out / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    manifest_path = out / 'artifact-manifest.json'
    assert not manifest_path.exists()
    manifest = dict(experimental=True, production_promotion=False, classes=521,
                    model='QAT-trained-INT8.tflite', sha256=sha256(out / 'QAT-trained-INT8.tflite'),
                    bytes=(out / 'QAT-trained-INT8.tflite').stat().st_size,
                    input=dict(shape=[1, 96, 64], dtype='int8', meaning='Official YAMNet log-mel patch; use FlatBuffer scale/zero point'),
                    output=dict(shape=[1, 521], dtype='int8', meaning='Original class order; dequantize with FlatBuffer scale/zero point'),
                    class_map=str(root / 'models/yamnet_class_map.csv'),
                    class_map_sha256=sha256(root / 'models/yamnet_class_map.csv'),
                    original_weights_sha256=sha256(root / 'models/yamnet-reference.h5'),
                    selected_epoch=training['selected_epoch'], optimizer_steps=training['optimizer_steps'],
                    plan_sha256=sha256(out / 'plan.json'), no_float_fallback=True,
                    frontend='External unchanged floating-point official YAMNet frontend; not included in the integer graph',
                    status='Research pilot only; quality and forgetting limitations documented in REPORT.uk.md')
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    saved_script = out / 'run_experiment.py'
    assert not saved_script.exists()
    saved_script.write_bytes(source_script.read_bytes())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
