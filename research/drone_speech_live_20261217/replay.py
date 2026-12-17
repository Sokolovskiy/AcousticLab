"""Replay development audio through the production Live Analysis components."""
import argparse
import csv
from collections import defaultdict
from dataclasses import replace
import importlib.metadata
import os
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from PySide6.QtWidgets import QApplication
from research.drone_false_alarms_20261214.analysis import Evaluation, paired
from research.drone_false_alarms_20261214.temporal import decisions
from research.drone_review_intake_20261213.intake import read, save, sha
from src.audio import AudioBlock, WindowBuffer
from src.config import Settings
from src.models.yamnet_extended import ExtendedYamnetAdapter
from src.ui.widgets import ModelPanel

MANIFEST = ROOT / 'research/drone_fpv_development_import_20261217/run-01/development-manifest.json'
QUEUE = ROOT / 'research/drone_fp32_readiness_20261216/runs/audit-02/negative-review-queue.csv'
PROTOCOL = QUEUE.parents[2] / 'protocol.json'
MODELS = ROOT / 'research/yamnet_extended/models'
WINDOW, HOP = .975, .5
INDEX = 521


def speech_queue():
    with QUEUE.open(encoding='utf-8', newline='') as stream:
        return [r for r in csv.DictReader(stream) if r['source_hint'] in ('speech', 'natural conversation')]


def replay(record, adapter, panel):
    path = ROOT / record['path']
    if sha(path) != record['sha256']:
        raise ValueError(f'Changed audio: {record["id"]}')
    pcm, rate = sf.read(path, dtype='float32', always_2d=True)
    if 'preview_seconds' in record:
        pcm = pcm[:round(record['preview_seconds'] * rate)]
    buf = WindowBuffer(WINDOW, HOP)
    best = None
    rows = []
    for offset in range(0, len(pcm), rate):
        windows, _ = buf.push(AudioBlock(pcm[offset:offset + rate], rate, offset))
        for window in windows:
            intervals = [(i, a) for i, a in enumerate(record.get('intervals', []))
                         if a['verified'] and a['label'] in (0, 1)
                         and window.start >= a['start'] - 1e-9 and window.end <= a['end'] + 1e-9]
            interval_id, truth = intervals[0] if intervals else (None, {})
            prediction = adapter.predict(window)
            policy = panel.detection_policy.decide(adapter, window)
            score = float(prediction.scores[INDEX])
            rows.append(dict(recording_id=record['id'], group_id=record['group_id'], family=record['family'],
                             scope=record['scope'], model_id=adapter.metadata['model_id'], rate=rate,
                             start=window.start, end=window.end, interval_id=interval_id,
                             interval_start=truth.get('start'), label=truth.get('label'),
                             score=score, threshold=float(policy.thresholds[INDEX]),
                             active=bool(policy.accepted(prediction.scores)[INDEX])))
            if best is None or score > best.scores[INDEX]:
                best = prediction
    return rows, best


def widget_check(panel, prediction):
    panel.show_below.setChecked(False)
    panel.set_prediction(prediction)
    accepted_view = any(panel.results.item(i, 0).text() == 'Drone' for i in range(panel.results.rowCount()))
    panel.show_below.setChecked(True)
    raw_row = next(i for i in range(panel.results.rowCount()) if panel.results.item(i, 0).text() == 'Drone')
    status = panel.results.item(raw_row, 2).text()
    above = bool(panel.detection_policy.decide(panel.adapter, prediction.window).accepted(prediction.scores)[INDEX])
    if accepted_view != above or status != ('Above threshold' if above else 'Below threshold'):
        raise ValueError('Live Analysis widget disagrees with its threshold policy')
    return dict(score=float(prediction.scores[INDEX]), status=status, shown_in_accepted_view=accepted_view)


def evaluate(rows, threshold):
    evaluation = Evaluation(rows)
    speech_idx = np.array([i for i, r in enumerate(rows) if r['family'] == 'speech'], dtype=int)
    speech = Evaluation([rows[i] for i in speech_idx])
    active_seconds = np.zeros(len(rows))
    for indices in evaluation.intervals.values():
        for i, following in zip(indices, indices[1:]):
            first, second = rows[i], rows[following]
            if first['label'] == 0 and second['start'] <= first['end']:
                active_seconds[i] = min(HOP, second['end'] - first['end'])

    def stats(evaluator, active, weights):
        result = evaluator.metric(active)
        result['active_negative_seconds'] = float(np.sum(weights[active]))
        result['active_negative_fraction'] = result['active_negative_seconds'] / result['negative_seconds']
        return result

    scores = np.array([row['score'] for row in rows], dtype=np.float32)
    baseline_pred = scores >= threshold
    baseline = stats(evaluation, baseline_pred, active_seconds)
    baseline['speech'] = stats(speech, baseline_pred[speech_idx], active_seconds[speech_idx])
    sweep = []
    for rule in ('single', '2_consecutive'):
        for value in sorted({float(np.float32(i / 100)) for i in range(1, 100)} | {threshold}):
            pred = scores >= value if rule == 'single' else np.asarray(decisions(rows, scores, value, rule), dtype=bool)
            result = stats(evaluation, pred, active_seconds)
            result['speech'] = stats(speech, pred[speech_idx], active_seconds[speech_idx])
            pair = paired(baseline, result)
            delay = pair['median_additional_delay_seconds']
            passes = (result['fa_per_hour'] <= .5 * baseline['fa_per_hour']
                      and result['active_negative_fraction'] <= baseline['active_negative_fraction']
                      and result['event_recall'] >= max(.9, baseline['event_recall'])
                      and delay is not None and delay <= 1.)
            sweep.append(dict(rule=rule, threshold=value, passes=passes,
                              paired_median_delay=delay, new_misses=pair['new_misses'], **result))
    return baseline, sweep


def main(output):
    import tensorflow as tf

    dependencies = {name: importlib.metadata.version(name) for name in ('numpy', 'soundfile', 'PySide6')}
    dependencies['tensorflow'] = tf.__version__
    app = QApplication([])
    settings = Settings()
    adapter = ExtendedYamnetAdapter(MODELS, 'fp32', settings.tflite_threads)
    if len(adapter.labels) != 522 or adapter.labels[INDEX].mid != 'custom:drone':
        raise ValueError('Unexpected model class map')
    panel = ModelPanel(adapter.name, '#3972c8', settings)
    panel.set_adapter(adapter)
    panel.k.setCurrentIndex(2)
    validation = [dict(r, scope='validation') for r in read(MANIFEST) if r['split'] == 'validation']
    diagnostic = [dict(r, scope='unreviewed_preview', group_id=r['group'], family=r['source_hint'],
                       preview_seconds=60) for r in speech_queue()]
    all_rows, checks, previews = [], [], []
    representative = None
    for record in validation + diagnostic:
        rows, best = replay(record, adapter, panel)
        all_rows.extend(rows)
        if best is not None and (record['scope'] == 'unreviewed_preview' or record['family'] == 'speech'):
            checks.append(dict(id=record['id'], **widget_check(panel, best)))
            representative = best
        if record['scope'] == 'unreviewed_preview':
            previews.append(dict(id=record['id'], group=record['group_id'], windows=len(rows),
                                 peak=max(r['score'] for r in rows),
                                 threshold_crossings=sum(r['active'] for r in rows), state='Unknown'))
    thresholds = {row['threshold'] for row in all_rows}
    if len(thresholds) != 1:
        raise ValueError('Baseline threshold changed inside replay')
    threshold = thresholds.pop()
    probes = []
    for score in (.5, threshold):
        values = representative.scores.copy()
        values[INDEX] = score
        probes.append(widget_check(panel, replace(representative, scores=values)))
    val_rows = [r for r in all_rows if r['scope'] == 'validation' and r['label'] is not None]
    if {(r['recording_id'], r['interval_id']) for r in val_rows if r['label'] == 1} != {
            (rec['id'], i) for rec in validation for i, interval in enumerate(rec['intervals'])
            if interval['verified'] and interval['label'] == 1}:
        raise ValueError('A positive interval has no evaluable window')
    baseline, sweep = evaluate(val_rows, threshold)
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'windows.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(all_rows)
    save(output / 'threshold-sweep.json', sweep)
    summaries = {}
    for rule in ('single', '2_consecutive'):
        variants = [v for v in sweep if v['rule'] == rule]
        summaries[rule] = dict(passing=sum(v['passes'] for v in variants),
                               best_recall=max(variants, key=lambda v: (v['event_recall'], -v['fa_per_hour'])),
                               at_baseline_threshold=next(v for v in variants if v['threshold'] == threshold))
    save(output / 'summary.json', dict(model_id=adapter.metadata['model_id'], threshold=threshold,
         windows=len(all_rows), validation_windows=len(val_rows), validation_records=len(validation),
         baseline=baseline, variants=summaries, speech_previews=previews, widget_checks=checks, synthetic_ui_probes=probes,
         input_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in (MANIFEST, QUEUE, PROTOCOL, Path(__file__),
             MODELS/'model_metadata.json', MODELS/'yamnet_extended_fp32.tflite', MODELS/'yamnet_extended_class_map.csv')},
         output_sha256={name: sha(output/name) for name in ('windows.csv', 'threshold-sweep.json')},
         dependencies=dependencies))
    app.quit()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args().output)
