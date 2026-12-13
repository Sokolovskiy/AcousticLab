"""Guard visual order, canonical class identity and draft persistence."""
import os
import sys
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate_sorted import AnnotationWindow, QtCore, QtWidgets, STATE_PRIORITY
from PySide6 import QtTest


def test_visual_order_keeps_canonical_edits_and_resume(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = AnnotationWindow(review_directory=tmp_path)
    window.audio_output.setMuted(True)
    assert window.original_details.isHidden()
    for i in range(window.record_list.count()):
        if window.record_list.item(i).data(QtCore.Qt.ItemDataRole.UserRole) == 'realdesed:004184':
            window.record_list.setCurrentRow(i)
            break
    assert window.current == 'realdesed:004184'
    header = window.table.verticalHeader()
    order = [header.logicalIndex(i) for i in range(522)]
    assert order[:7] == [48, 348, 373, 349, 368, 371, 380]
    assert sorted(order) == list(range(522))
    original = window.records[window.current]['original_annotation']
    app.processEvents()
    event_header = window.events.verticalHeader()
    starts = [float(window.events.item(event_header.logicalIndex(i), 1).text()) for i in range(window.events.rowCount())]
    assert starts == sorted(starts)
    assert window.events.item(event_header.logicalIndex(0), 4).text() == 'Keys jangling'
    window.events.item(0, 1).setText('0.01')
    app.processEvents()
    assert event_header.logicalIndex(0) == 0
    window.events.item(0, 1).setText(str(original['events'][0]['start']))
    app.processEvents()
    assert window.events.item(0, 4).text() == 'Walk, footsteps'
    assert window.events.horizontalHeader().logicalIndex(1) == 4
    assert not window.events.item(0, 4).flags() & QtCore.Qt.ItemFlag.ItemIsEditable
    window.events.item(0, 0).setText('373')
    assert window.events.item(0, 4).text() == 'Keys jangling'
    window.events.item(0, 0).setText('48')
    assert window.collect()['clip_states'] == original['clip_states']
    window.table.cellWidget(373, 4).setCurrentText('Unknown')
    app.processEvents()
    priorities = [STATE_PRIORITY[window.table.cellWidget(header.logicalIndex(i), 4).currentText()] for i in range(522)]
    assert priorities == sorted(priorities)
    assert window.collect()['clip_states'][373] == 'Unknown'
    assert window.collect()['clip_states'][348] == 'Positive'
    assert original['clip_states'][373] == 'Positive'
    window.table.setCurrentCell(348, 0)
    window.add_event()
    assert window.collect()['events'][-1]['index'] == 348
    assert window.save_current()
    window.close()
    resumed = AnnotationWindow(review_directory=tmp_path)
    assert resumed.current == 'realdesed:004184'
    assert resumed.collect()['clip_states'][373] == 'Unknown'
    assert resumed.events.item(resumed.events.rowCount()-1, 4).text() == 'Door'
    app.processEvents()
    header = resumed.events.verticalHeader()
    starts = [float(resumed.events.item(header.logicalIndex(i), 1).text()) for i in range(resumed.events.rowCount())]
    assert starts == sorted(starts)
    assert resumed.timer.isActive()
    assert all(resumed.split.itemText(i) != 'holdout' for i in range(resumed.split.count()))
    resumed.close()


def test_event_click_seeks_and_highlights_without_changing_annotations(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = AnnotationWindow(review_directory=tmp_path)
    window.audio_output.setMuted(True)
    for i in range(window.record_list.count()):
        if window.record_list.item(i).data(QtCore.Qt.ItemDataRole.UserRole) == 'realdesed:004184':
            window.record_list.setCurrentRow(i)
            break
    window.show()
    for _ in range(50):
        if window.player.isSeekable():
            break
        QtTest.QTest.qWait(100)
    assert window.player.isSeekable()
    app.processEvents()
    before = window.collect()
    header = window.events.verticalHeader()
    row = header.logicalIndex(0)
    start = float(window.events.item(row, 1).text())
    end = float(window.events.item(row, 2).text())
    rect = window.events.visualItemRect(window.events.item(row, 4))
    assert rect.isValid() and window.events.viewport().rect().contains(rect.center())
    QtTest.QTest.mouseClick(window.events.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=rect.center())
    QtTest.QTest.qWait(100)
    assert round(start * 1000) <= window.player.position() < round(end * 1000)
    assert window.player.playbackState() == window.player.PlaybackState.PlayingState
    assert window.event_region.getRegion() == (start, end)
    assert not window.event_region.movable
    after = window.collect()
    assert after['clip_states'] == before['clip_states'] and after['events'] == before['events']
    assert window.events.viewport().height() >= 5 * window.events.verticalHeader().defaultSectionSize()
    assert window.review_tables.widget(1) is window.events
    for _ in range(35):
        if window.event_playback_bounds is None:
            break
        QtTest.QTest.qWait(100)
    assert window.event_playback_bounds is None
    assert window.player.playbackState() == window.player.PlaybackState.PausedState
    assert abs(window.player.position() - round(end * 1000)) < 30
    window.seek_event(row)
    assert window.event_playback_bounds == (round(start * 1000), round(end * 1000))
    window.events.item(row, 2).setText(str(end - .01))
    assert window.event_playback_bounds is None
    assert window.player.playbackState() == window.player.PlaybackState.PausedState
    assert window.event_region.getRegion() == (start, end - .01)
    window.events.item(row, 2).setText('nan')
    assert window.event_region is None
    window.events.item(row, 2).setText(str(end))
    assert window.event_region.getRegion() == (start, end)
    window.seek_event(row)
    other = header.logicalIndex(1)
    window.seek_event(other)
    assert window.event_playback_bounds[0] == round(float(window.events.item(other, 1).text()) * 1000)
    window.play.click()
    assert window.event_playback_bounds is None
    window.seek_event(row)
    window.seek.sliderMoved.emit(1000)
    assert window.event_playback_bounds is None
    window.seek_event(row)
    window.record_list.setCurrentRow(0)
    assert window.event_region is None
    assert window.event_playback_bounds is None
    window.close()
