"""Exercise the reused GUI against development audio from every imported corpus."""
import os
import sys
NATIVE='--native' in sys.argv
if not NATIVE:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
PREFIX='gui-smoke-native' if NATIVE else 'gui-smoke'
from datetime import datetime, timezone

from annotate_expansion import AnnotationWindow, DATA as HERE, legacy
from core import read, write
from PySide6 import QtCore, QtWidgets
from PySide6.QtMultimedia import QMediaPlayer

app = QtWidgets.QApplication(sys.argv[:1])
output = HERE / 'local-review' / ('smoke-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'))
output.mkdir(parents=True)
window = AnnotationWindow(review_directory=output)
window.audio_output.setMuted(True)
window.show()
results = []
rows = [row for row in read(HERE/'development-manifest.json')['records']]
selected = []
for dataset in sorted({row['dataset'] for row in rows}):
    selected.append(next(row for row in rows if row['dataset']==dataset))
position = 0


def start():
    global position
    if position == len(selected):
        finish()
        return
    row = selected[position]
    for index in range(window.record_list.count()):
        if window.record_list.item(index).data(QtCore.Qt.ItemDataRole.UserRole) == row['record_id']:
            window.record_list.setCurrentRow(index)
            break
    window.play.click()
    QtCore.QTimer.singleShot(1800, pause)


def pause():
    row = selected[position]
    result = dict(dataset=row['dataset'], record_id=row['record_id'], sample_rate=row['acoustics']['sample_rate'],
                  channels=row['acoustics']['channels'],duration_seconds=row['acoustics']['duration_seconds'],
                  playback_advanced=window.player.position()>100,
                  imported_events_displayed=window.events.rowCount()==len(row['original_annotation'].get('events',[])))
    window.pause.click()
    result['pause_state'] = window.player.playbackState()==QMediaPlayer.PlaybackState.PausedState
    window.seek.sliderMoved.emit(1000)
    results.append(result)
    QtCore.QTimer.singleShot(400, advance)


def advance():
    global position
    result = results[-1]
    result['seek_position_ms'] = window.player.position()
    result['backend_error'] = window.player.errorString()
    result['saved_pending'] = window.save_current() and window.annotations[window.current]['status']=='pending'
    result['pass'] = (result['playback_advanced'] and result['pause_state'] and
                      abs(result['seek_position_ms']-1000)<150 and not result['backend_error'] and
                      result['imported_events_displayed'] and result['saved_pending'])
    if result['dataset']=='TUT-SED2017':
        window.grab().save(str(HERE/'figures'/(PREFIX+'.png')))
    position += 1
    start()


def finish():
    result = dict(records=results,holdout_locked=all(window.split.itemText(i)!='holdout' for i in range(window.split.count())),
                  human_reviewed=0, manual_listening=False, application_audio_muted=True,
                  system_volume_changed=False, offscreen_widget_rendered=not NATIVE,native_windows_rendered=NATIVE)
    result['pass'] = len(results)==len(selected) and all(item['pass'] for item in results) and result['holdout_locked']
    write(HERE/(PREFIX+'.json'),result)
    print(result,flush=True)
    window.close()
    app.exit(0 if result['pass'] else 1)


QtCore.QTimer.singleShot(700,start)
sys.exit(app.exec())
