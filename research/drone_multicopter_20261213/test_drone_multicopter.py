"""Verify leakage prevention and temporal metrics with hand-computed examples."""
import numpy as np
import pytest

from research.drone_multicopter_20261213.core import (
    choose_threshold, evaluate, paired_bootstrap, split_records, validate, weights, windows,
)


def record(name="a", label=0, **changes):
    value = dict(id=name, path=f"data/{name}.wav", duration=3., group_id=name,
                 sha256=name, pcm_sha256=name, source_url="https://example.org",
                 license="CC0", verification="controlled_recording", evidence="Protocol",
                 family="fan", split="train", independent_session=True, previously_reviewed=False,
                 intervals=[dict(start=0., end=3., label=label, verified=True)])
    value.update(changes)
    return value


def test_unknown_and_unverified_are_excluded():
    row = record(intervals=[dict(start=0., end=1., label=None, verified=True),
                            dict(start=1., end=2., label=0, verified=False),
                            dict(start=2., end=3., label=1, verified=True)])
    assert [w["start"] for w in windows(row)] == [2.]


def test_events_use_adjacency_and_union_exposure():
    rows = list(windows(record()))
    result = evaluate(rows, [.9, .9, .1, .9, .9], .5)
    assert result["false_alarms"] == 2
    assert result["negative_seconds"] == pytest.approx(2.975)
    assert result["false_alarms_per_hour"] == pytest.approx(7200/2.975)
    separated = [rows[0], rows[2]]
    assert evaluate(separated, [.9, .9], .5)["false_alarms"] == 2
    assert evaluate(separated, [.9, .9], .5)["negative_seconds"] == pytest.approx(1.95)


def test_events_do_not_cross_recordings_or_annotation_intervals():
    a = list(windows(record()))[0]
    b = dict(a, recording_id="b")
    c = dict(a, interval_id=1, start=1., end=1.975)
    assert evaluate([a, b, c], [1., 1., 1.], .5)["false_alarms"] == 3


def test_latency_uses_window_end_and_misses_are_censored():
    rows = list(windows(record(label=1))) + list(windows(record("miss", label=1)))
    result = evaluate(rows, [.1, .9, .9, .9, .9] + [.1]*5, .5)
    assert result["event_recall"] == .5
    assert result["detected_interval_latency_seconds"] == [1.475]


def test_threshold_sweep_does_not_exploit_one_continuous_false_alarm():
    rows = list(windows(record())) + list(windows(record("positive", label=1)))
    baseline = evaluate(rows, [.9, .1, .1, .1, .1] + [.1]*5, .5)
    candidate = np.array([.6]*5 + [.8]*5)
    best, _ = choose_threshold(rows, candidate, baseline)
    assert best["threshold"] == .8
    assert best["recall"] == 1.
    assert best["false_alarms"] == 0
    assert best["negative_window_rate"] == 0


def test_impossible_threshold_can_select_no_alarms():
    rows = list(windows(record())) + list(windows(record("positive", label=1)))
    baseline = evaluate(rows, [.1]*10, .5)
    best, _ = choose_threshold(rows, np.array([.7]*10, dtype=np.float32), baseline)
    assert best["recall"] == 0.
    assert best["false_alarms"] == 0


def test_transitive_duplicates_and_sessions_stay_together():
    rows = [record("a", session_id="same"), record("b", session_id="same", pcm_sha256="dup"),
            record("c", pcm_sha256="dup"), record("d"), record("e")]
    split_records(rows)
    assert len({r["split"] for r in rows[:3]}) == 1
    assert len({r["group_id"] for r in rows[:3]}) == 1


def test_previous_origins_never_enter_test():
    rows = [record(str(i), previously_reviewed=True) for i in range(10)]
    split_records(rows)
    assert not any(r["split"] == "test" for r in rows)


def test_cross_split_duplicates_and_holdout_fail_closed():
    a, b = record(), record("b", sha256="a", split="validation")
    with pytest.raises(ValueError, match="crosses splits"):
        validate([a, b], check_files=False)
    with pytest.raises(ValueError, match="Holdout"):
        validate([record(path="FinalHoldout/a.wav")], check_files=False)


def test_group_weights_do_not_favor_long_or_fragmented_sessions():
    rows = list(windows(record())) + list(windows(record("b", group_id="a")))
    rows += list(windows(record("c", duration=2.)))
    values = weights(rows)
    assert sum(v for r, v in zip(rows, values) if r["group_id"] == "a") == pytest.approx(
        sum(v for r, v in zip(rows, values) if r["group_id"] == "c"))


def test_bootstrap_is_paired_reproducible_and_reports_undefined():
    rows = list(windows(record())) + list(windows(record("positive", label=1)))
    scores = [.1]*5 + [.9]*5
    a = paired_bootstrap(rows, scores, scores, .5, .5, repeats=100)
    assert a == paired_bootstrap(rows, scores, scores, .5, .5, repeats=100)
    assert a["intervals"]["recall_delta"]["ci95"] == [0., 0.]
    assert a["intervals"]["recall_delta"]["valid_replicates"] < 100


def test_metrics_reject_nonfinite_or_unknown():
    rows = list(windows(record()))
    with pytest.raises(ValueError):
        evaluate(rows, [np.nan]*5, .5)
    rows[0]["label"] = None
    with pytest.raises(ValueError):
        evaluate(rows, [.1]*5, .5)


@pytest.mark.parametrize("rate,expected_patches", [(16000, 1), (44100, 2), (48000, 1), (96000, 1)])
def test_native_window_preprocessing_matches_production(tmp_path, monkeypatch, rate, expected_patches):
    import soundfile as sf
    from research.drone_multicopter_20261213 import run
    from research.drone_multicopter_20261213.core import digest
    from src.models.yamnet import patches
    pcm = np.random.default_rng(1).normal(0, .01, (round(rate * 1.1), 1)).astype(np.float32)
    path = tmp_path / "fixture.wav"
    sf.write(path, pcm, rate, subtype="FLOAT")
    monkeypatch.setattr(run, "ROOT", tmp_path)
    expected, _ = patches(pcm[:round(.975*rate)], rate)
    observed = []

    class Embedded:
        def __init__(self, value):
            self.value = value

        def numpy(self):
            return np.zeros((len(self.value), 1024), dtype=np.float32)

    class Baseline:
        def predict(self, features):
            observed.append(features.copy())
            return np.zeros(522, dtype=np.float32)

    row = record(path="fixture.wav", duration=1.1, sha256=digest(path),
                 intervals=[dict(start=0., end=1.1, label=0, verified=True)])
    output = tmp_path / "run"
    rows, embedding, scores, mel = run.feature_data([row], {"train"},
        lambda value, training: Embedded(value), Baseline(), output)
    assert len(rows) == 1 and len(mel[0]) == expected_patches
    np.testing.assert_array_equal(observed[0], expected)
    assert embedding.shape == (1, 1024) and scores.shape == (1, 522)


def test_http_ranges_reject_full_response_before_reading_body(tmp_path, monkeypatch):
    from research.drone_multicopter_20261213 import download
    monkeypatch.setattr(download, "LAB", tmp_path)
    monkeypatch.setattr(download.time, "sleep", lambda _: None)

    class Response:
        status_code = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            raise AssertionError("Full archive body must not be consumed")

    monkeypatch.setattr(download.requests, "get", lambda *args, **kwargs: Response())
    with pytest.raises(RuntimeError, match="Range response mismatch"):
        download.RemoteFile("https://example.org/archive", 200).read(10)


def test_http_range_cache_preserves_seek_semantics(tmp_path, monkeypatch):
    from research.drone_multicopter_20261213 import download
    monkeypatch.setattr(download, "LAB", tmp_path)
    calls = []

    class Response:
        status_code = 206
        headers = {"Content-Range": "bytes 0-199/200"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield bytes(range(200))

    def get(*args, **kwargs):
        calls.append(kwargs)
        return Response()

    monkeypatch.setattr(download.requests, "get", get)
    stream = download.RemoteFile("https://example.org/archive", 200)
    stream.seek(-10, 2)
    assert stream.read(4) == bytes(range(190, 194))
    assert stream.tell() == 194
    stream.seek(2)
    assert stream.read(3) == bytes([2, 3, 4])
    assert len(calls) == 1 and calls[0]["stream"]
