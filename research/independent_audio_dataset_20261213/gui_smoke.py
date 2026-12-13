"""Exercise real Windows multimedia playback without marking a human review."""
import sys
import argparse
from datetime import datetime, timezone
from pathlib import Path

from PySide6 import QtCore, QtWidgets
from PySide6.QtMultimedia import QMediaPlayer

from annotate import AnnotationWindow
from core import HERE, write

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=HERE / 'local-review' / ('smoke-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
app = QtWidgets.QApplication(sys.argv[:1])
window = AnnotationWindow(review_directory=args.output / 'reviews')
window.show()
result = dict(manual_listening=False, manual_ground_truth_created=False, holdout_opened=False)


def start():
    window.play.click()
    QtCore.QTimer.singleShot(1800, pause)


def pause():
    result['playback_advanced'] = window.player.position() > 100
    window.pause.click()
    result['pause_state'] = window.player.playbackState() == QMediaPlayer.PlaybackState.PausedState
    window.seek.setValue(1200)
    window.seek.sliderMoved.emit(1200)
    QtCore.QTimer.singleShot(400, finish)


def finish():
    result['seek_position_ms'] = window.player.position()
    result['backend_error'] = window.player.errorString()
    result['record_count'] = window.record_list.count()
    result['waveform_items'] = len(window.wave.listDataItems())
    result['spectrogram_present'] = len(window.spectrum.items()) > 0
    result['holdout_locked'] = all(window.split.itemText(index) != 'holdout' for index in range(window.split.count()))
    result['pass'] = result['playback_advanced'] and result['pause_state'] and abs(result['seek_position_ms'] - 1200) < 150 and not result['backend_error'] and result['holdout_locked']
    window.grab().save(str(args.output / 'gui-smoke.png'))
    write(args.output / 'gui-smoke.json', result)
    window.message.setText('GUI smoke: ' + ('PASS' if result['pass'] else 'FAIL') + ' — це не ручна валідація')
    print(result, flush=True)


QtCore.QTimer.singleShot(700, start)
sys.exit(app.exec())
