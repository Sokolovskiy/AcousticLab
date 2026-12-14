"""Replay a frozen, explicitly development-only audio subset through production code."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import soundfile as sf
from src.audio import AudioWindow
from src.config import Settings
from src.live_thresholds import LiveThresholdPolicy
from src.models.catalog import load_model
from src.temporal_summary import TemporalSummary

HERE = Path(__file__).resolve().parent
MANIFEST = ROOT / 'research/drone_false_alarms_20261214/manifest.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, value):
    with (HERE / name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def runs(values):
    result = []
    for i, value in enumerate(values):
        if i == 0 or value != values[i - 1]:
            result.append([i, i + 1, value])
        else:
            result[-1][1] = i + 1
    return result


def main():
    records = json.loads(MANIFEST.read_text(encoding='utf-8'))
    # Predeclared selection independent of predictions; no reserved manifests are read.
    families = ['drone', 'quiet_indoor', 'wind', 'engine', 'fan', 'speech', 'replayed_siren_alarm']
    selected = [next(r for r in records if r['family'] == family and
                     r['split'] in ('train', 'validation') and
                     'test' not in r.get('previous_use', '').lower() and r['license'] == 'CC-BY-4.0')
                for family in families]
    for row in selected:
        assert sha(ROOT / row['path']) == row['sha256']
    settings = Settings()
    adapter = load_model('extended_fp32', settings, manual_selection=True)
    policy = LiveThresholdPolicy(settings)
    save('manifest.json', selected)
    save('config.json', dict(initial_head='e1fcba464fd0c9adab84841fe40c1c719bc0fb12',
        settings=asdict(settings), model=adapter.metadata, summary_seconds=3,
        support_rule='max(2, ceil(n/2))', interval='(t-3,t]',
        families=families, full_windows_only=True, max_audio_seconds=10,
        model_key='extended_fp32', final_holdout_used=False))
    (HERE / 'requirements-lock.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    reports = []
    timelines = {}
    for row in selected:
        audio, rate = sf.read(ROOT / row['path'], dtype='float32', always_2d=True)
        audio = audio[:10 * rate]
        buffer = TemporalSummary(adapter.labels)
        timeline = []
        for start_sample in range(0, len(audio) - round(.975 * rate) + 1, round(.5 * rate)):
            end_sample = start_sample + round(.975 * rate)
            window = AudioWindow(audio[start_sample:end_sample], rate, start_sample / rate, end_sample / rate)
            p = adapter.predict(window)
            original = p.scores.copy()
            decision = policy.decide(adapter, window)
            accepted = p.top(522)[decision.accepted(p.scores)[p.top(522)]]
            current = int(accepted[0]) if len(accepted) else None
            buffer.add(p)
            stable = buffer.result(decision.thresholds)
            np.testing.assert_array_equal(original, p.scores)
            timeline.append(dict(end=window.end, current=current, stable=stable.index,
                count=stable.count, preliminary=stable.preliminary,
                scores_sha256=hashlib.sha256(p.scores.tobytes()).hexdigest(),
                stable_score=float(stable.means[stable.index]) if stable.index is not None else None))
        raw = [r['current'] for r in timeline]
        stable = [r['stable'] for r in timeline]
        short = [run for run in runs(raw) if run[2] is not None and run[1] - run[0] <= 2]
        delays = []
        for begin, end, index in runs(raw):
            if index is None:
                continue
            hit = next((j for j in range(begin, end) if stable[j] == index), None)
            if hit is not None:
                delays.append(timeline[hit]['end'] - timeline[begin]['end'])
        reports.append(dict(id=row['id'], family=row['family'], windows=len(raw),
            current_transitions=max(0, len(runs(raw)) - 1), stable_transitions=max(0, len(runs(stable)) - 1),
            short_current_runs=len(short), short_runs_without_same_stable_winner=sum(
                not any(stable[j] == index for j in range(begin, end)) for begin, end, index in short),
            confirmation_delay_from_current_run_start_seconds=delays,
            false_events=None, annotated_short_event_misses=None, physical_onset_latency=None,
            limitation='No exhaustive 522-class temporal ground truth; run metrics are descriptive proxies.'))
        timelines[row['id']] = timeline
        print(row['id'], reports[-1]['current_transitions'], reports[-1]['stable_transitions'], flush=True)
    save('metrics.json', reports)
    save('timelines.json', timelines)
    paths = [MANIFEST, ROOT / adapter.metadata['model_path'],
             ROOT / 'research/yamnet_extended/models/yamnet_extended_class_map.csv',
             ROOT / 'research/yamnet_extended/models/model_metadata.json', ROOT / 'profiles/live-thresholds.json',
             ROOT / 'models/registry.json']
    paths += [ROOT / row['path'] for row in selected]
    paths += list((ROOT / 'src').rglob('*.py'))
    paths += list(HERE.glob('*.py')) + list(HERE.glob('*.json')) + [HERE / 'requirements-lock.txt']
    save('SHA256.json', {p.relative_to(ROOT).as_posix(): sha(p) for p in paths})


if __name__ == '__main__':
    main()
