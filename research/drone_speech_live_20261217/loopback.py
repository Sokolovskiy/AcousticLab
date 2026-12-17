"""Play local speech previews and measure the default WASAPI loopback path."""
import argparse
import csv
import math
from pathlib import Path
import time

from replay import (AudioBlock, QApplication, ExtendedYamnetAdapter, HOP, INDEX, MODELS, ModelPanel,
                    ROOT, Settings, WINDOW, WindowBuffer, np, save, sf, sha, speech_queue, widget_check)
from research.drone_multicopter_v2_20261214.prepare import ncc_match
from scipy.signal import resample_poly
import pyaudiowpatch as pa
from src.audio import CaptureSource


def capture(item, playback, device):
    path = ROOT / item['path']
    if sha(path) != item['sha256']:
        raise ValueError('Preview source changed')
    pcm, native = sf.read(path, dtype='float32', always_2d=True)
    rate = int(device['defaultSampleRate'])
    factor = math.gcd(rate, native)
    expected = resample_poly(pcm[:6 * native].mean(axis=1), rate // factor, native // factor)
    rendered = np.repeat((expected * .35)[:, None], playback['channels'], axis=1).astype(np.float32)
    blocks = []
    source = CaptureSource(blocks.append, device=int(device['index']), rate=rate,
                           loopback=True, channels=int(device['maxInputChannels']))
    source.start()
    try:
        time.sleep(.15)
        playback['stream'].write(rendered.tobytes())
        time.sleep(.35)
    finally:
        source.close()
    if not blocks:
        raise RuntimeError('Loopback received no audio')
    if len({b.epoch for b in blocks}) != 1 or source.overflow_events:
        raise RuntimeError('Discontinuous capture, repeat with a stable output device')
    observed = np.concatenate([b.samples.mean(axis=1) for b in blocks])
    # Align the multi-second speech envelope, independent of endpoint phase response.
    hop = round(rate * .01)

    def envelope(pcm):
        frames = pcm[:len(pcm) // hop * hop].reshape(-1, hop)
        return np.sqrt(np.mean(frames ** 2, axis=1))

    anchor = envelope(expected)[25:-25]
    received = envelope(observed)
    match = ncc_match(anchor, received, 0.) if len(received) >= len(anchor) else None
    if match is None or match['ncc'] < .8:
        peak = float(np.max(np.abs(observed)))
        raise RuntimeError(f'Expected speech could not be verified: captured {len(observed)/rate:.2f}s, '
                           f'peak {peak:.6g}, NCC {match["ncc"] if match else None}')
    start = (match['offset_samples'] - 25) * hop
    anchor_start = start + rate
    search_start = max(0, anchor_start - round(.15 * rate))
    search_end = min(len(observed), anchor_start + round(1.15 * rate))
    region = observed[search_start:search_end]
    waveform = ncc_match(expected[rate:2 * rate], region, .3) if len(region) >= rate else None
    if waveform is None:
        raise RuntimeError(f'No matching waveform close to speech envelope alignment {match["ncc"]:.3f}')
    start = search_start + waveform['offset_samples'] - rate
    return blocks, rate, (max(0, start), min(len(observed), start + len(expected))), match['ncc'], waveform['ncc']


def main(output):
    app = QApplication([])
    adapter = ExtendedYamnetAdapter(MODELS, 'fp32', 2)
    panel = ModelPanel(adapter.name, '#3972c8', Settings())
    panel.set_adapter(adapter)
    panel.k.setCurrentIndex(2)
    previews = {}
    for item in speech_queue():
        if item['source_hint'] == 'speech' and float(item['seconds']) >= 4:
            previews.setdefault(item['group'], item)
    rows, captures, rejected = [], [], []
    with pa.PyAudio() as audio:
        loopback = audio.get_default_wasapi_loopback()
        device = audio.get_device_info_by_index(audio.get_host_api_info_by_type(pa.paWASAPI)['defaultOutputDevice'])
        rate = int(loopback['defaultSampleRate'])
        channels = min(2, int(device['maxOutputChannels']))
        stream = audio.open(format=pa.paFloat32, channels=channels, rate=rate,
                            output=True, output_device_index=int(device['index']))
        try:
            for item in list(previews.values())[:3]:
                try:
                    blocks, rate, (start, end), envelope_ncc, waveform_ncc = capture(
                        item, dict(stream=stream, channels=channels), loopback)
                except RuntimeError as error:
                    rejected.append(dict(id=item['id'], reason=str(error)))
                    continue
                buf = WindowBuffer(WINDOW, HOP)
                best = None
                for block in blocks:
                    windows, _ = buf.push(block)
                    for window in windows:
                        if window.start * rate < start or window.end * rate > end:
                            continue
                        prediction = adapter.predict(window)
                        decision = panel.detection_policy.decide(adapter, window)
                        score = float(prediction.scores[INDEX])
                        rows.append(dict(id=item['id'], model_id=adapter.metadata['model_id'], rate=rate,
                                         start=window.start, end=window.end, score=score,
                                         threshold=float(decision.thresholds[INDEX]),
                                         active=bool(decision.accepted(prediction.scores)[INDEX])))
                        if best is None or score > best.scores[INDEX]:
                            best = prediction
                if best is None:
                    raise RuntimeError('No complete speech windows captured')
                captures.append(dict(id=item['id'], source_sha256=item['sha256'], envelope_ncc=envelope_ncc,
                                     waveform_ncc=waveform_ncc,
                                     windows=sum(row['id'] == item['id'] for row in rows),
                                     threshold_crossings=sum(row['active'] for row in rows if row['id'] == item['id']),
                                     **widget_check(panel, best)))
        finally:
            stream.close()
    output.mkdir(parents=True, exist_ok=False)
    score_log = output / 'loopback-windows.csv'
    if rows:
        with score_log.open('x', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    save(output / 'loopback-summary.json', dict(endpoint=loopback['name'], model_id=adapter.metadata['model_id'],
         model_sha256=adapter.metadata['sha256'], captures=captures, rejected=rejected,
         score_log_sha256=sha(score_log) if rows else None))
    app.quit()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args().output)
