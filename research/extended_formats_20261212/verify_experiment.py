"""Independently recompute saved-score metrics and replay deployment contracts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import run_experiment as e
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    assert args.run_name not in ('.', '..') and Path(args.run_name).name == args.run_name
    run = e.HERE / 'runs' / args.run_name
    target = run / 'verification.json'
    assert not target.exists()
    assert e.read(run / 'completion.json')['completed']
    assert e.read(run / 'integrity-result.json')['unchanged']
    micro = e.read(run / 'micro-audit.json')
    for source in micro['source_evidence']:
        assert e.sha256(Path(source['path'])) == source['sha256']
    assert e.read(run / 'completion.json')['script_sha256'] == e.sha256(e.HERE / 'run_experiment.py')
    plan = e.read(run / 'plan.json')
    if (run / 'recovery-lineage.json').exists():
        lineage = e.read(run / 'recovery-lineage.json')
        assert e.sha256(run / 'training-source-script.py') == lineage['training_source_sha256']
        assert e.sha256(Path(lineage['source']) / 'plan.json') == lineage['source_plan_sha256']
        for name, value in lineage['source_files'].items():
            assert e.sha256(run / name) == value and e.sha256(Path(lineage['source']) / name) == value
    before = e.read(run / 'integrity-before.json')
    # Recheck deployment/settings protection without repeating the large audio archive scan.
    checked = []
    for path, digest in before.items():
        p = Path(path)
        if p.suffix in ('.tflite', '.py', '.json', '.csv') and 'deps' not in p.parts and 'deps-qat075' not in p.parts:
            assert e.sha256(p) == digest, path
            checked.append(path)
    original = list(csv.DictReader((e.ROOT / 'models/yamnet_class_map.csv').open(encoding='utf-8-sig')))
    labels = list(csv.DictReader((run / 'yamnet_extended_class_map.csv').open(encoding='utf-8')))
    assert labels[:521] == original and labels[521] == dict(index='521', mid='custom:drone', display_name='Drone')
    for a in plan['groups']:
        for b in plan['groups']:
            if a < b:
                for field in ('src_file', 'sha256', 'decoded_pcm_sha256'):
                    assert not ({r[field] for r in plan['groups'][a]} & {r[field] for r in plan['groups'][b]})
    initial = np.load(run / 'initial-trainable-weights.npz')
    selected = np.load(run / 'selected-trainable-weights.npz')
    training = e.read(run / 'training-result.json')
    history = e.read(run / 'training-history.json')
    assert training['training_performed'] and training['total_optimizer_steps'] == 3 * len(plan['groups']['train'])
    best = min(history[1:], key=lambda r: (r['validation_objective'], r['epoch']))
    assert training['selected_epoch'] == best['epoch'] and training['bn_unchanged']
    assert e.sha256(run / f"epoch-{best['epoch']}.weights.h5") == training['selected_checkpoint_sha256']
    for row in training['weight_changes']:
        a, b = initial[f"w{row['index']}"], selected[f"w{row['index']}"]
        assert hashlib.sha256(a.tobytes()).hexdigest() == row['before_sha256']
        assert hashlib.sha256(b.tobytes()).hexdigest() == row['after_sha256']
        assert int(np.count_nonzero(a != b)) == row['changed_elements']
        assert float(np.max(np.abs(a - b))) == row['max_abs_delta']
    assert any(r['changed_elements'] for r in training['weight_changes'])
    head = e.make_head()
    qat = e.tfmot.quantization.keras.quantize_model(head)
    for layer in qat.layers:
        if isinstance(getattr(layer, 'layer', None), e.tf.keras.layers.BatchNormalization):
            layer.trainable = False
            layer.layer.trainable = False
    for layer in qat.submodules:
        if isinstance(layer, e.tf.keras.layers.BatchNormalization):
            layer.trainable = False
    bn_ids = {id(w) for layer in qat.submodules if isinstance(layer, e.tf.keras.layers.BatchNormalization) for w in layer.weights}
    for i, w in enumerate(w for w in qat.trainable_weights if id(w) not in bn_ids):
        np.testing.assert_array_equal(w.numpy(), initial[f'w{i}'])
    qat.load_weights(str(run / f"epoch-{best['epoch']}.weights.h5"))
    original_bn = {l.name: l.get_weights() for l in head.layers if isinstance(l, e.tf.keras.layers.BatchNormalization)}
    verified_bn = 0
    for layer in qat.submodules:
        if isinstance(layer, e.tf.keras.layers.BatchNormalization):
            for a, b in zip(original_bn[layer.name], layer.get_weights()):
                np.testing.assert_array_equal(a, b)
                verified_bn += 1
    assert verified_bn == 81
    results = e.read(run / 'evaluation.json')
    score_checks = 0
    ranking_diagnostics = {}
    for split, result in results.items():
        ranking_diagnostics[split] = {}
        clips = np.load(run / f'{split}-clip-scores.npz')
        windows = np.load(run / f'{split}-window-scores.npz')
        meta = e.read(run / f'{split}-windows.json')
        rows = (e.read(run / 'drone-diagnostic-plan.json')['records'] if split == 'drone_diagnostic'
                else plan['groups'][split])
        for name in clips.files:
            assert clips[name].shape == (len(rows), 522) and windows[name].shape == (len(meta), 522)
            assert np.isfinite(windows[name]).all() and np.min(windows[name]) >= 0 and np.max(windows[name]) <= 1
            for i in range(len(rows)):
                ix = [j for j, r in enumerate(meta) if r['record'] == i]
                np.testing.assert_allclose(windows[name][ix].mean(0), clips[name][i], rtol=0, atol=1e-7)
            expected_mae = float(np.abs(windows[name] - windows['Extended_FP32']).mean())
            recorded = result['models'][name]['numerical_window']['all_522']
            assert abs(recorded['all_classes_mae'] - expected_mae) < 1e-7
            if split != 'drone_diagnostic':
                rank = np.argsort(-clips[name], axis=1, kind='stable')
                assert sum(rank[i, 0] in r['expected'] for i, r in enumerate(rows)) == result['models'][name]['top1']
                assert sum(bool(set(rank[i, :5]) & set(r['expected'])) for i, r in enumerate(rows)) == result['models'][name]['top5']
                old_rank = np.argsort(-clips[name][:, :521], axis=1, kind='stable')
                ranking_diagnostics[split][name] = dict(
                    top1_among_original_521=sum(int(old_rank[i, 0] in r['expected']) for i,r in enumerate(rows)),
                    top5_among_original_521=sum(int(bool(set(old_rank[i, :5]) & set(r['expected']))) for i,r in enumerate(rows)),
                    drone_is_top1=int(np.count_nonzero(rank[:,0] == 521)))
            else:
                for threshold, confusion in result['models'][name]['drone_fixed_thresholds'].items():
                    truth = np.array([r['category'] == 'Drone' for r in rows])
                    pred = clips[name][:, 521] >= float(threshold)
                    assert confusion == dict(tp=int(sum(pred & truth)), fp=int(sum(pred & ~truth)),
                                             fn=int(sum(~pred & truth)), tn=int(sum(~pred & ~truth)))
            score_checks += 1
    paths = e.read(run / 'model-paths.json')
    audits = e.read(run / 'graph-audit.json')
    warm = np.load(run / 'benchmark-input.npy')
    checkpoint_scores = qat(warm, training=False).numpy()[0]
    fake_reference = np.load(run / 'test-window-scores.npz')['QAT_fake_quant'][0]
    np.testing.assert_allclose(checkpoint_scores, fake_reference, rtol=0, atol=1e-6)
    replay = {}
    for name, path in paths.items():
        assert e.graph_stats(Path(path))['sha256'] == audits[name]['sha256']
        obj = e.interpreter(path)
        assert list(obj.get_input_details()[0]['shape']) == [1, 96, 64]
        assert list(obj.get_output_details()[0]['shape']) == [1, 522]
        y = e.invoke(obj, warm)
        test = np.load(run / 'test-window-scores.npz')[name][0]
        np.testing.assert_array_equal(y, test)
        replay[name] = dict(finite=True, outputs=len(y), sha256=e.sha256(Path(path)))
    # Bind the evidence files after successful independent checks.
    inventory = {str(p.relative_to(run)): e.sha256(p) for p in run.rglob('*') if p.is_file()}
    e.write(target, dict(passed=True, score_checks=score_checks, protected_rechecked=len(checked),
        tensor_replays=replay, selected_weights_changed=True, labels_522_preserved=True,
        bn_tensors_independently_verified=verified_bn, checkpoint_fake_quant_replayed=True,
        checkpoint_fake_quant_max_abs=float(np.max(np.abs(checkpoint_scores - fake_reference))),
        ranking_diagnostics=ranking_diagnostics,
        evidence_sha256=inventory, verifier_sha256=e.sha256(Path(__file__))))
    print('Verification passed', flush=True)


if __name__ == '__main__':
    main()
