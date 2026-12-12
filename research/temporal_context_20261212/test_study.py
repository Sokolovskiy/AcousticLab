"""Checks for timing, padding and event scoring independent of model quality."""
import importlib.util
from pathlib import Path
import numpy as np

SPEC = importlib.util.spec_from_file_location('temporal_study', Path(__file__).with_name('study.py'))
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_window_boundaries():
    np.testing.assert_allclose(study.starts(5, .975, .5), np.arange(9)*.5)
    np.testing.assert_allclose(study.starts(.2, .975, .5), [0])
    np.testing.assert_allclose(study.starts(.975, .975, .5), [0])
    assert study.starts(10, .975, 1)[-1]+.975 <= 10


def test_patch_count_and_padding():
    for duration, count in [(.495,1), (.975,1), (1.455,2), (1.935,3), (2.895,5)]:
        mel, padding = study.frontend(np.ones(round(duration*16000), np.float32))
        assert mel.shape == (count,96,64)
        assert abs(padding-max(0,.975-duration)) < 1e-7


def test_padding_does_not_change_full_windows():
    wave = np.random.default_rng(12).normal(size=15600).astype(np.float32)
    expected, _ = study.frontend(wave)
    for policy in ('reflect', 'repeat'):
        actual, padding = study.frontend(wave, policy)
        np.testing.assert_array_equal(expected, actual)
        assert padding == 0


def test_short_padding_is_explicit():
    wave = np.linspace(-.5,.5,4000, dtype=np.float32)
    zero, padding = study.frontend(wave)
    repeat, other = study.frontend(wave, 'repeat')
    assert padding == other == .725
    assert not np.array_equal(zero, repeat)
