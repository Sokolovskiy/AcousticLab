"""Review prepared Drone queues without predictions or changes to parent research."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf
from PySide6 import QtGui

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = ROOT / "research/drone_multicopter_20261213"
LEGACY = ROOT / "research/independent_audio_dataset_20261213"
sys.path.insert(0, str(LEGACY))
import annotate as legacy

QtCore, QtWidgets = legacy.QtCore, legacy.QtWidgets
PROTOCOL = "electric-multicopter-human-review-v1"


def sha(path):
    return legacy.sha(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(directory=HERE):
    directory = Path(directory)
    if (directory / "queue-lock.json").exists():
        verify(directory)
        return
    if (directory / "development-manifest.json").exists():
        raise FileExistsError("Incomplete preparation exists; never overwrite the manifest")
    directory.mkdir(parents=True, exist_ok=True)
    canonical = ROOT / "research/yamnet_extended/models/yamnet_extended_class_map.csv"
    mapping = read(ROOT / "research/non_music_expansion_20261213/class-mapping.json")
    classes = mapping["classes"]
    assert len(classes) == 522 and classes[521]["mid"] == "custom:drone"
    class_map = dict(classes=classes, canonical_sha256=sha(canonical))
    negative_path, fpv_path = PARENT / "negative-review-queue.json", PARENT / "fpv-review-queue.json"
    negative, fpv = read(negative_path), read(fpv_path)
    source_records = {}
    for split in ("development", "validation"):
        for row in read(ROOT / f"research/non_music_expansion_20261213/{split}-manifest.json")["records"]:
            source_records[row["record_id"]] = row
    entries = [("negative", row) for row in negative["records"]] + [("fpv", row) for row in fpv["examples"]]
    records = []
    for index, (kind, item) in enumerate(entries):
        source = ROOT / item["path"]
        if sha(source) != item["sha256"]:
            raise ValueError("Queued audio changed")
        path = directory / "audio" / f"{index:02d}-{source.name}"
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            shutil.copy2(source, path)
        if sha(path) != item["sha256"]:
            raise ValueError("Review copy checksum mismatch")
        info = sf.info(path)
        original = source_records.get(item.get("record_id"), {})
        records.append(dict(record_id=item.get("record_id", "fpv:" + source.stem), split="development",
            source_split=item.get("source_split"), kind=kind, path=path.relative_to(directory).as_posix(),
            source_path=item["path"], sha256=item["sha256"],
            source_category="Негативи: " + item["requested_negative_family"] if kind == "negative" else "FPV: кандидат для перевірки",
            family=item.get("requested_negative_family"),
            source_group=item.get("source_group", item.get("master_group")),
            license=original.get("license", "Невстановлені права; карантин FPV"),
            source_url=original.get("source_url", fpv.get("source_url")),
            quarantined=kind == "fpv", physical_onset_known=False,
            acoustics=dict(duration_seconds=info.duration, sample_rate=info.samplerate, channels=info.channels),
            original_annotation=dict(clip_states=["Unknown"]*522, events=[],
                provenance="Черга ручної перевірки; вихідної підтвердженої мітки Drone немає")))
    write(directory / "class-mapping.json", class_map)
    for split in ("development", "validation"):
        write(directory / f"{split}-manifest.json", dict(class_map_sha256=class_map["canonical_sha256"],
              records=records if split == "development" else [],
              note="Dedicated review queue; source splits and groups retained; not a new training split"))
    write(directory / "queue-lock.json", dict(protocol=PROTOCOL,
        parents={p.relative_to(ROOT).as_posix(): sha(p) for p in (negative_path, fpv_path, canonical)},
        files={name: sha(directory / name) for name in ("class-mapping.json", "development-manifest.json", "validation-manifest.json")},
        records=len(records), negatives=len(negative["records"]), fpv=len(fpv["examples"])))


def verify(directory=HERE):
    directory = Path(directory)
    lock = read(directory / "queue-lock.json")
    for path, expected in lock["parents"].items():
        if sha(ROOT / path) != expected:
            raise ValueError("Parent queue or canonical class map changed")
    for path, expected in lock["files"].items():
        if sha(directory / path) != expected:
            raise ValueError("Review manifest changed")
    for row in read(directory / "development-manifest.json")["records"]:
        if sha(directory / row["path"]) != row["sha256"]:
            raise ValueError("Review audio changed")


def validate_review(annotation, record):
    legacy.validate_annotation(annotation, record)
    if annotation.get("review_scope") != [521] or any(s != "Unknown" for s in annotation["clip_states"][:521]):
        raise ValueError("Редагуйте лише Drone (521); решта категорій мають залишатися Unknown")
    if annotation.get("family_audibility") not in ("Unknown", "Positive", "Negative"):
        raise ValueError("Невалідна оцінка фонового звуку")
    for event in annotation["events"]:
        if event["index"] != 521:
            raise ValueError("Інтервали дозволені лише для Drone, індекс 521")
    ordered = sorted(annotation["events"], key=lambda e: e["start"])
    if any(a["end"] > b["start"] for a,b in zip(ordered, ordered[1:])):
        raise ValueError("Інтервали не повинні перекриватися")
    state = annotation["clip_states"][521]
    if state == "Negative" and any(e["state"] != "Negative" for e in ordered):
        raise ValueError("Negative для всього запису суперечить Positive/Unknown інтервалу")
    if state == "Unknown" and any(e["state"] == "Positive" for e in ordered):
        raise ValueError("Якщо є підтверджений Positive інтервал, стан запису має бути Positive")
    if annotation["status"] == "reviewed":
        if not annotation.get("full_clip_listened"):
            raise ValueError("Для reviewed підтвердьте повне прослуховування")
        if state == "Positive" and not any(e["state"] == "Positive" for e in ordered):
            raise ValueError("Для Positive позначте хоча б один чутний Positive інтервал")
        if state == "Unknown" and not annotation.get("comments", "").strip():
            raise ValueError("Для reviewed + Unknown поясніть невизначеність у коментарі")


class ReviewWindow(legacy.AnnotationWindow):
    def __init__(self, directory=HERE, review_directory=None):
        font_path = Path("C:/Windows/Fonts/segoeui.ttf")
        if font_path.is_file():
            font_id = QtGui.QFontDatabase.addApplicationFont(str(font_path))
            families = QtGui.QFontDatabase.applicationFontFamilies(font_id)
            if families:
                QtWidgets.QApplication.instance().setFont(QtGui.QFont(families[0], 10))
        self.ready = False
        self.last_reviewer = ""
        self.playback_end = None
        verify(directory)
        super().__init__(directory=directory, review_directory=review_directory or Path(directory)/"local-review/default")
        self.setWindowTitle("AcousticLab — Drone: негативи та FPV — ручна перевірка")
        self.split.hide()
        self.class_filter.hide()
        self.search.setText("521")
        self.search.setReadOnly(True)
        self.table.setMaximumHeight(90)
        self.table.verticalHeader().hide()
        self.table.setCurrentCell(521, 4)
        for index in range(521):
            self.table.cellWidget(index, 4).setEnabled(False)
        self.events.setMaximumHeight(200)
        self.export_button.hide()
        row = QtWidgets.QHBoxLayout()
        self.centralWidget().layout().insertLayout(2, row)
        self.listened = QtWidgets.QCheckBox("Прослухано весь запис")
        row.addWidget(self.listened)
        row.addWidget(QtWidgets.QLabel("Фоновий звук із назви черги:"))
        self.family = QtWidgets.QComboBox()
        for label, state in (("Невідомо / не застосовується", "Unknown"), ("Чутно", "Positive"), ("Не чутно", "Negative")):
            self.family.addItem(label, state)
        row.addWidget(self.family)
        whole = QtWidgets.QPushButton("Інтервал на весь запис")
        row.addWidget(whole)
        whole.clicked.connect(self.add_whole_interval)
        help_text = QtWidgets.QLabel("Drone: Positive — електричний мультикоптер чутно хоча б на частині запису; Negative — не чутно ніде; Unknown — не впевнені. FPV лишається в карантині незалежно від оцінки звуку.")
        help_text.setWordWrap(True)
        self.centralWidget().layout().insertWidget(3, help_text)
        self.events.cellClicked.connect(self.play_interval)
        self.player.positionChanged.connect(self.limit_interval)
        self.seek.sliderMoved.connect(lambda _: self.cancel_interval())
        self.play.clicked.connect(self.cancel_interval)
        self.ready = True
        self.update_extra()
        if self.review_path.exists():
            for rid, annotation in self.annotations.items():
                validate_review(annotation, self.records[rid])
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(5000)
        self.timer.timeout.connect(self.save_current)
        self.timer.start()
        cursor = self.review_directory / "cursor.json"
        if cursor.exists():
            rid = read(cursor).get("record_id")
            for i in range(self.record_list.count()):
                if self.record_list.item(i).data(QtCore.Qt.ItemDataRole.UserRole) == rid:
                    self.record_list.setCurrentRow(i)
                    break

    def update_extra(self):
        if not self.ready or not self.current:
            return
        annotation = self.annotations.get(self.current, {})
        self.listened.setChecked(annotation.get("full_clip_listened", False))
        self.family.setCurrentIndex(max(0, self.family.findData(annotation.get("family_audibility", "Unknown"))))
        self.family.setEnabled(self.records[self.current]["kind"] == "negative")
        if not self.reviewer.text():
            self.reviewer.setText(self.last_reviewer)
        self.table.setCurrentCell(521, 4)
        self.cancel_interval()

    def load_record(self, item, previous=None):
        if hasattr(self, "reviewer") and self.reviewer.text().strip():
            self.last_reviewer = self.reviewer.text().strip()
        old = self.current
        super().load_record(item, previous)
        if self.current != old:
            self.update_extra()

    def collect(self):
        annotation = super().collect()
        annotation.update(review_scope=[521], protocol_version=PROTOCOL,
            full_clip_listened=self.listened.isChecked(), family_audibility=self.family.currentData(),
            audio_sha256=self.records[self.current]["sha256"],
            source_group=self.records[self.current]["source_group"],
            quarantined=self.records[self.current]["quarantined"], license_review_resolved=False)
        return annotation

    def save_current(self):
        if not self.ready or not self.current:
            return True
        try:
            annotation = self.collect()
            validate_review(annotation, self.records[self.current])
            previous = self.annotations.get(self.current)
            comparable = {k:v for k,v in (previous or {}).items() if k != "reviewed_at"}
            if comparable == annotation:
                return True
            annotation["reviewed_at"] = datetime.now(timezone.utc).isoformat()
            self.review_directory.mkdir(parents=True, exist_ok=True)
            history = self.review_directory / "history.jsonl"
            with history.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(manifest_sha256=self.manifest_hash, annotation=annotation), ensure_ascii=False)+"\n")
            updated = dict(self.annotations, **{self.current: annotation})
            legacy.save_review(self.review_path, updated, self.records, self.mapping["canonical_sha256"], self.manifest_hash)
            self.annotations = updated
            temporary = self.review_directory / "cursor.tmp"
            temporary.write_text(json.dumps(dict(record_id=self.current)), encoding="utf-8")
            temporary.replace(self.review_directory / "cursor.json")
            reviewed = sum(a["status"] == "reviewed" for a in updated.values())
            self.progress.setText(f"{reviewed}/{len(self.records)} reviewed")
            self.message.setText("Збережено окремо від пілота; автозбереження кожні 5 с")
            return True
        except (ValueError, OSError, AttributeError) as error:
            self.message.setText("Не збережено: " + str(error))
            return False

    def add_whole_interval(self):
        duration = self.records[self.current]["acoustics"]["duration_seconds"]
        self.add_event(dict(index=521, start=0., end=duration, state=self.table.cellWidget(521, 4).currentText()))

    def add_event(self, event=None):
        super().add_event(event)
        row = self.events.rowCount()-1
        item = self.events.item(row, 3)
        state = QtWidgets.QComboBox()
        state.addItems(["Unknown", "Positive", "Negative"])
        state.setCurrentText(item.text())
        state.currentTextChanged.connect(item.setText)
        self.events.setCellWidget(row, 3, state)
        index = self.events.item(row, 0)
        index.setFlags(index.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)

    def play_interval(self, row, column):
        try:
            start, end = [float(self.events.item(row, c).text()) for c in (1, 2)]
            if not all(math.isfinite(v) for v in (start,end)) or not 0 <= start < end <= self.records[self.current]["acoustics"]["duration_seconds"]:
                return
            self.playback_end = round(end*1000)
            self.player.setPosition(round(start*1000))
            self.player.play()
        except (ValueError, AttributeError):
            pass

    def cancel_interval(self):
        self.playback_end = None

    def limit_interval(self, position):
        if self.playback_end is not None and position >= self.playback_end:
            self.player.pause()
            self.cancel_interval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    prepare()
    if args.prepare:
        print(read(HERE / "queue-lock.json"))
        return
    app = QtWidgets.QApplication(sys.argv[:1])
    window = ReviewWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
