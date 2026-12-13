"""Exercise reused GUI playback, scope guard, history, autosave and resume without human labels."""
import os
import sys
import tempfile
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--native', action='store_true')
parser.add_argument('--output', type=Path)
args = parser.parse_args()

if '--native' not in sys.argv:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from annotate_audit import AnnotationWindow, HERE, SOURCE, QtCore, QtWidgets, export_session
from audit import read, write
from PySide6.QtMultimedia import QMediaPlayer

output = args.output or HERE
output.mkdir(parents=True, exist_ok=True)
result_name = 'gui-smoke-native.json' if args.native else 'gui-smoke.json'
if (output/result_name).exists():
    raise SystemExit('Result exists; use --output with a new directory')

app = QtWidgets.QApplication(sys.argv[:1])
temporary = tempfile.TemporaryDirectory()
directory = Path(temporary.name)
window = AnnotationWindow(review_directory=directory)
window.audio_output.setMuted(True)
window.show()
queue = read(HERE/'review-queue.json')['records']
selected = [next(r for r in queue if r['dataset'] == dataset) for dataset in sorted({r['dataset'] for r in queue})]
results = []
position = 0


def start():
    if position == len(selected):
        finish()
        return
    row = selected[position]
    window.split.setCurrentText(row['split'])
    for i in range(window.record_list.count()):
        if window.record_list.item(i).data(QtCore.Qt.ItemDataRole.UserRole) == row['record_id']:
            window.record_list.setCurrentRow(i)
            break
    assert window.current == row['record_id']
    assert window.events.rowCount() == len(window.records[window.current]['original_annotation']['events'])
    assert window.wave.listDataItems() and window.spectrum.items()
    window.play.click()
    QtCore.QTimer.singleShot(1400, pause)


def pause():
    results.append(dict(dataset=selected[position]['dataset'], record_id=window.current,
                        playback_advanced=window.player.position() > 100))
    window.pause.click()
    results[-1]['paused'] = window.player.playbackState() == QMediaPlayer.PlaybackState.PausedState
    window.seek.sliderMoved.emit(1000)
    QtCore.QTimer.singleShot(350, advance)


def advance():
    global position
    result = results[-1]
    result['seek_ok'] = abs(window.player.position()-1000) < 150
    result['backend_error'] = window.player.errorString()
    if result['dataset'] == 'ESC-50':
        original = window.records[window.current]['original_annotation']
        index = next(i for i, state in enumerate(original['clip_states']) if state == 'Positive')
        window.table.cellWidget(index, 4).setCurrentText('Unknown')
        window.add_event(dict(index=index, start=.1, end=.4, state='Positive'))
        assert window.save_current()
        draft = read(window.review_path)['annotations'][window.current]
        result['draft_annotation_edit_persisted'] = draft['clip_states'][index] == 'Unknown' and draft['events'][-1]['end'] == .4
        window.events.item(window.events.rowCount()-1, 2).setText('0.5')
        assert window.save_current()
        result['draft_interval_edit_persisted'] = read(window.review_path)['annotations'][window.current]['events'][-1]['end'] == .5
        window.table.cellWidget(index, 4).setCurrentText('Positive')
        window.events.removeRow(window.events.rowCount()-1)
    # A real timer timeout, rather than a save-button click, must persist this draft.
    window.comments.setText('Automated smoke draft; no human listening or annotation decisions')
    window.timer.timeout.emit()
    result['autosaved'] = read(window.review_path)['annotations'][window.current]['comments'] == window.comments.text()
    result['pass'] = all(result[k] for k in ('playback_advanced', 'paused', 'seek_ok', 'autosaved')) and not result['backend_error']
    if result['dataset'] == 'ESC-50':
        result['pass'] = result['pass'] and result['draft_annotation_edit_persisted'] and result['draft_interval_edit_persisted']
    if selected[position]['dataset'] == 'RealDESED':
        window.grab().save(str(output/('gui-smoke-native.png' if args.native else 'gui-smoke.png')))
    position += 1
    start()


def finish():
    record_id = window.current
    split = window.active_split
    original_scope = window.scope.text()
    window.scope.setText('999')
    scope_guard = not window.save_current()
    window.scope.setText(original_scope)
    assert window.save_current()
    window.close()
    restored = AnnotationWindow(review_directory=directory)
    restored.audio_output.setMuted(True)
    resumed = restored.current == record_id and restored.active_split == split and restored.comments.text().startswith('Automated smoke')
    history = read(restored.review_path)['history']
    export_session(directory, directory/'export.json')
    exported = read(directory/'export.json')
    result = dict(records=results, holdout_locked=all(restored.split.itemText(i) != 'holdout' for i in range(restored.split.count())),
                  scope_guard=scope_guard, resumed=resumed, history_preserved=len(history)>0,
                  pending_excluded_from_export=not exported['annotations'], human_reviewed=0,
                  manual_listening=False, application_audio_muted=True, native='--native' in sys.argv,
                  system_volume_changed=False)
    result['pass'] = all(r['pass'] for r in results) and all(result[k] for k in ('holdout_locked', 'scope_guard', 'resumed', 'history_preserved', 'pending_excluded_from_export'))
    name = 'gui-smoke-native.json' if '--native' in sys.argv else 'gui-smoke.json'
    write(output/name, result)
    print(result, flush=True)
    restored.close()
    temporary.cleanup()
    app.exit(0 if result['pass'] else 1)


QtCore.QTimer.singleShot(500, start)
QtCore.QTimer.singleShot(90000, lambda: app.exit(2))
sys.exit(app.exec())
