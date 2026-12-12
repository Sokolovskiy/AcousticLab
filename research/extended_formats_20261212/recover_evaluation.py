"""Recover evaluation from completed QAT training after a metadata-only failure."""
import argparse
import hashlib
import shutil
import traceback
from pathlib import Path

import run_experiment as e
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    for value in (args.source, args.run_name):
        assert value not in ('.', '..') and Path(value).name == value
    source = e.HERE / 'runs' / args.source
    out = e.HERE / 'runs' / args.run_name
    assert e.read(source / 'integrity-result.json')['unchanged']
    assert 'SymbolicTensor' in e.read(source / 'failure.json')['traceback']
    out.mkdir(parents=True, exist_ok=False)
    before = e.snapshot()
    e.write(out / 'integrity-before.json', before)
    try:
        e.tf.keras.utils.set_random_seed(e.SEED)
        e.tf.config.experimental.enable_op_determinism()
        groups = e.prepare(out)
        history = e.read(source / 'training-history.json')
        assert [r['optimizer_steps'] for r in history] == [0, 60, 120, 180]
        selected = min(history[1:], key=lambda r: (r['validation_objective'], r['epoch']))['epoch']
        copied = ['reconstruction.json', 'training-history.json', 'initial-trainable-weights.npz',
            'selected-trainable-weights.npz', 'Extended-FP16.tflite', 'Extended-INT16x8.tflite',
            'Extended-QAT-untrained-control.tflite', 'Extended-QAT-trained-INT8.tflite',
            'epoch-1.weights.h5', 'epoch-2.weights.h5', 'epoch-3.weights.h5']
        for name in copied:
            assert not (out / name).exists()
            shutil.copyfile(source / name, out / name)
        shutil.copyfile(source / 'script-invoked.py', out / 'training-source-script.py')
        assert e.sha256(out / 'training-source-script.py') == e.read(source / 'plan.json')['script_sha256']
        lineage = dict(source=str(source), recovery_script_sha256=e.sha256(Path(__file__)),
            training_source_sha256=e.sha256(out / 'training-source-script.py'),
            source_plan_sha256=e.sha256(source / 'plan.json'),
            source_files={name: e.sha256(source / name) for name in copied},
            reason='Training and export succeeded; metadata access to wrapped Dense symbolic kernel failed before evaluation.',
            optimizer_resumed=False, evaluation_previously_performed=False,
            policy='Copy verified artifacts into a fresh run; no source file or model overwritten.')
        e.write(out / 'recovery-lineage.json', lineage)
        head = e.make_head()
        qat = e.tfmot.quantization.keras.quantize_model(head)
        bn = []
        for layer in qat.layers:
            if isinstance(getattr(layer, 'layer', None), e.tf.keras.layers.BatchNormalization):
                layer.trainable = False
                layer.layer.trainable = False
        for layer in qat.submodules:
            if isinstance(layer, e.tf.keras.layers.BatchNormalization):
                layer.trainable = False
                bn.extend(layer.weights)
        bn_before = [w.numpy().copy() for w in bn]
        bn_ids = {id(w) for w in bn}
        weights = [w for w in qat.trainable_weights if id(w) not in bn_ids]
        initial = np.load(out / 'initial-trainable-weights.npz')
        for i, w in enumerate(weights):
            np.testing.assert_array_equal(w.numpy(), initial[f'w{i}'])
        qat.load_weights(str(out / f'epoch-{selected}.weights.h5'))
        assert all(np.array_equal(a, w.numpy()) for a, w in zip(bn_before, bn))
        saved = np.load(out / 'selected-trainable-weights.npz')
        changes = []
        for i, w in enumerate(weights):
            a, b = initial[f'w{i}'], w.numpy()
            np.testing.assert_array_equal(b, saved[f'w{i}'])
            changes.append(dict(index=i, name=w.name, shape=list(a.shape),
                before_sha256=hashlib.sha256(a.tobytes()).hexdigest(), after_sha256=hashlib.sha256(b.tobytes()).hexdigest(),
                changed_elements=int(np.count_nonzero(a != b)), elements=a.size,
                max_abs_delta=float(np.max(np.abs(b-a))), l2_delta=float(np.linalg.norm(b-a))))
        assert sum(r['changed_elements'] for r in changes) > 0
        kernel = next(w.numpy() for w in weights if tuple(w.shape) == (1024, 522))
        bias = next(w.numpy() for w in weights if tuple(w.shape) == (522,))
        dense = next(l for l in head.layers if isinstance(l, e.tf.keras.layers.Dense))
        e.write(out / 'training-result.json', dict(training_performed=True, total_optimizer_steps=180,
            selected_epoch=selected, selected_optimizer_steps=selected * len(groups['train']),
            selected_checkpoint_sha256=e.sha256(out / f'epoch-{selected}.weights.h5'), bn_unchanged=True,
            bn_tensors=len(bn), trainable_tensors=len(weights), weight_changes=changes,
            drone_kernel_max_delta=float(np.max(np.abs(kernel[:,521]-dense.kernel.numpy()[:,521]))),
            drone_bias_delta=float(bias[521]-dense.bias.numpy()[521]),
            note='Actual optimizer training from source run; metadata repaired from tracked variables. No targeted Drone training.'))
        manifest = e.ROOT / 'research/yamnet_extended/datasets/datasets_manifest.csv'
        records = []
        for r in e.csv.DictReader(manifest.open(encoding='utf-8')):
            if r['split'] == 'test':
                path = manifest.parent / 'original' / r['original_filename']
                assert e.sha256(path) == r['checksum']
                records.append(dict(dataset='Extended-original-test', category=r['labels'], path=str(path),
                    sha256=r['checksum'], src_file=r['recording_id'], expected=[521] if r['labels']=='Drone' else []))
        groups['drone_diagnostic'] = records
        e.write(out / 'drone-diagnostic-plan.json', dict(records=records, manifest_sha256=e.sha256(manifest),
            purpose='Post-selection preservation diagnostic; not independent Drone evaluation'))
        paths = dict(Extended_FP32=e.EXT / 'yamnet_extended_fp32.tflite', Extended_PTQ_INT8=e.EXT / 'yamnet_extended_int8.tflite',
            Extended_FP16=out / 'Extended-FP16.tflite', Extended_INT16x8=out / 'Extended-INT16x8.tflite',
            QAT_untrained_control=out / 'Extended-QAT-untrained-control.tflite',
            Extended_QAT_INT8=out / 'Extended-QAT-trained-INT8.tflite')
        e.write(out / 'model-paths.json', {n: str(p) for n,p in paths.items()})
        print(f'Recovered epoch {selected}, 180 actual training steps; starting untouched evaluation', flush=True)
        e.evaluate(out, paths, groups, head, qat)
        e.write(out / 'completion.json', dict(completed=True, hardware_validated=False,
            script_sha256=e.sha256(e.HERE / 'run_experiment.py'), recovery_script_sha256=e.sha256(Path(__file__))))
    except Exception:
        e.write(out / 'failure.json', dict(traceback=traceback.format_exc()))
        raise
    finally:
        after = e.snapshot()
        changes = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
        e.write(out / 'integrity-result.json', dict(unchanged=not changes, files=len(before), changed_paths=changes))
        assert not changes, changes


if __name__ == '__main__':
    main()
