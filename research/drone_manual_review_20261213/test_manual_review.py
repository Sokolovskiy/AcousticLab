"""Exercise real queue playback and isolated review persistence without user decisions."""
import copy
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtWidgets, QtCore
from PySide6.QtTest import QTest
from research.drone_manual_review_20261213 import review


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def annotation():
    record = review.read(review.HERE / "development-manifest.json")["records"][0]
    result = review.legacy.initial_annotation(record)
    result.update(review_scope=[521], family_audibility="Unknown", full_clip_listened=True)
    return record, result


def test_reviewed_requires_identity_and_full_listening():
    record, row = annotation()
    row.update(status="reviewed", reviewer="", comments="Uncertain sound")
    with pytest.raises(ValueError, match="identity"):
        review.validate_review(row, record)
    row.update(reviewer="fixture", full_clip_listened=False)
    with pytest.raises(ValueError, match="прослуховування"):
        review.validate_review(row, record)


def test_only_drone_and_nonoverlapping_intervals():
    record, row = annotation()
    row["clip_states"][0] = "Positive"
    with pytest.raises(ValueError, match="лише Drone"):
        review.validate_review(row, record)
    row["clip_states"][0] = "Unknown"
    row["clip_states"][521] = "Positive"
    row["events"] = [dict(index=521, start=0., end=1., state="Positive"),
                     dict(index=521, start=.5, end=1.5, state="Unknown")]
    with pytest.raises(ValueError, match="перекриватися"):
        review.validate_review(row, record)


def test_states_require_consistent_temporal_evidence():
    record, row = annotation()
    row.update(status="reviewed", reviewer="fixture")
    row["clip_states"][521] = "Positive"
    with pytest.raises(ValueError, match="хоча б один"):
        review.validate_review(row, record)
    row["clip_states"][521] = "Unknown"
    with pytest.raises(ValueError, match="поясніть"):
        review.validate_review(row, record)
    row["comments"] = "Cannot distinguish motor from multicopter"
    review.validate_review(row, record)
    row["clip_states"][521] = "Negative"
    row["events"] = [dict(index=521, start=0., end=1., state="Positive")]
    with pytest.raises(ValueError, match="суперечить"):
        review.validate_review(row, record)


def test_real_queue_save_resume_and_playback(app, tmp_path):
    before = {p: review.sha(review.ROOT/p) for p in review.read(review.HERE/"queue-lock.json")["parents"]}
    window = review.ReviewWindow(review_directory=tmp_path)
    window.show()
    assert len(window.records) == 20 and window.record_list.count() == 20
    assert window.table.rowCount() == 522
    assert window.table.isRowHidden(0) and not window.table.isRowHidden(521)
    assert all(s == "Unknown" for r in window.records.values() for s in r["original_annotation"]["clip_states"])
    window.audio_output.setVolume(0.)
    window.player.play()
    QTest.qWait(1300)
    position = window.player.position()
    assert position > 500, window.player.errorString()
    window.player.pause()
    first = window.current
    window.reviewer.setText("test-fixture-only")
    window.listened.setChecked(True)
    window.table.cellWidget(521, 4).setCurrentText("Negative")
    window.status.setCurrentText("reviewed")
    assert window.save_current()
    saved = review.read(window.review_path)["annotations"][first]
    assert saved["clip_states"][521] == "Negative" and saved["full_clip_listened"]
    assert saved["review_scope"] == [521] and saved["license_review_resolved"] is False
    window.record_list.setCurrentRow(9)
    assert window.records[window.current]["quarantined"] is True
    assert not window.family.isEnabled()
    assert window.table.cellWidget(521, 4).currentText() == "Unknown"
    window.close()
    restored = review.ReviewWindow(review_directory=tmp_path)
    assert restored.current == list(restored.records)[9]
    assert restored.annotations[first]["reviewed_at"] == saved["reviewed_at"]
    restored.close()
    assert all(review.sha(review.ROOT/p) == checksum for p, checksum in before.items())


def test_reviewer_persists_across_records_and_restarts(app, tmp_path):
    window = review.ReviewWindow(review_directory=tmp_path)
    window.reviewer.setText("session-reviewer")
    window.reviewer.editingFinished.emit()
    window.record_list.setCurrentRow(1)
    assert window.reviewer.text() == "session-reviewer"
    window.record_list.setCurrentRow(2)
    assert window.reviewer.text() == "session-reviewer"
    window.close()
    restored = review.ReviewWindow(review_directory=tmp_path)
    assert restored.reviewer.text() == "session-reviewer"
    restored.close()


def test_status_buttons_and_saved_list_refresh_preserve_playback(app, tmp_path):
    window = review.ReviewWindow(review_directory=tmp_path)
    window.audio_output.setVolume(0.)
    window.player.play()
    QTest.qWait(350)
    window.player.pause()
    position = window.player.position()
    current = window.current
    assert window.status.isHidden()
    window.status_buttons["flagged"].click()
    assert window.status_buttons["flagged"].isChecked()
    assert not window.status_buttons["pending"].isChecked()
    assert window.save_current()
    assert "[flagged]" in window.record_list.currentItem().text()
    assert window.current == current and window.player.position() == position
    window.status_buttons["pending"].click()
    assert window.save_current()
    assert "[pending]" in window.record_list.currentItem().text()
    window.close()


def test_playback_end_checks_listened_but_pause_and_next_record_do_not(app, tmp_path):
    window = review.ReviewWindow(review_directory=tmp_path)
    window.audio_output.setVolume(0.)
    assert not window.listened.isChecked()
    window.player.play()
    QTest.qWait(300)
    window.player.pause()
    assert not window.listened.isChecked()
    window.record_list.setCurrentRow(9)
    assert not window.listened.isChecked()
    window.player.play()
    QTest.qWait(1800)
    assert window.player.mediaStatus() == window.player.MediaStatus.EndOfMedia
    assert window.listened.isChecked()
    window.record_list.setCurrentRow(10)
    assert not window.listened.isChecked()
    window.close()


def test_saved_status_obeys_pending_filter(app, tmp_path):
    window = review.ReviewWindow(review_directory=tmp_path)
    window.status_filter.setCurrentText("pending")
    old = window.current
    window.status_buttons["flagged"].click()
    assert window.save_current()
    assert window.current != old
    assert all("[flagged]" not in window.record_list.item(i).text()
               for i in range(window.record_list.count()) if not window.record_list.item(i).isHidden())
    window.close()


def test_session_identity_does_not_reattribute_unchanged_reviews(app, tmp_path):
    window = review.ReviewWindow(review_directory=tmp_path)
    window.reviewer.setText("original-reviewer")
    window.comments.setText("Original draft")
    assert window.save_current()
    rid = window.current
    window.reviewer.setText("next-reviewer")
    assert window.save_current()
    assert review.read(window.review_path)["annotations"][rid]["reviewer"] == "original-reviewer"
    window.comments.setText("Rechecked by a different reviewer")
    assert window.save_current()
    assert review.read(window.review_path)["annotations"][rid]["reviewer"] == "next-reviewer"
    window.close()
