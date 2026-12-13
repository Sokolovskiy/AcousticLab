"""Standalone blind annotation desktop application; imports no classifier code."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import soundfile as sf
from PySide6 import QtCore, QtWidgets
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from scipy import signal

from core import HERE, SPLITS, STATES, export_reviews, initial_annotation, read, save_review, sha, validate_annotation


class AnnotationWindow(QtWidgets.QMainWindow):
    def __init__(self, directory=HERE, holdout=False, review_directory=None):
        super().__init__()
        self.directory = Path(directory)
        self.review_directory = Path(review_directory or self.directory / 'local-review' / ('holdout' if holdout else 'development'))
        self.mapping = read(self.directory / 'class-mapping.json')
        self.classes = self.mapping['classes']
        self.current = None
        self.annotations = {}
        self.records = {}
        self.loading = False
        self.setWindowTitle('AcousticLab — Blind Audio Annotation' + (' — HOLDOUT REVIEW' if holdout else ''))
        self.resize(1440, 940)
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QVBoxLayout(root)
        warning = 'Окрема ручна перевірка Final Holdout. Заборонено використовувати для розробки.' if holdout else 'Сліпа перевірка. Передбачення моделей відсутні. Final Holdout заблокований.'
        layout.addWidget(QtWidgets.QLabel(warning))
        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        self.split = QtWidgets.QComboBox()
        self.split.addItems(['holdout'] if holdout else ['development', 'validation'])
        controls.addWidget(self.split)
        self.category_filter = QtWidgets.QComboBox()
        controls.addWidget(self.category_filter)
        self.status_filter = QtWidgets.QComboBox()
        self.status_filter.addItems(['all statuses', 'pending', 'reviewed', 'flagged'])
        controls.addWidget(self.status_filter)
        self.class_filter = QtWidgets.QComboBox()
        self.class_filter.addItem('Усі підтверджені категорії', None)
        for row in self.classes:
            self.class_filter.addItem(f"{row['index']} {row['display_name']}", int(row['index']))
        controls.addWidget(self.class_filter)
        self.progress = QtWidgets.QLabel()
        controls.addWidget(self.progress)
        panes = QtWidgets.QSplitter()
        layout.addWidget(panes)
        self.record_list = QtWidgets.QListWidget()
        self.record_list.setMinimumWidth(240)
        panes.addWidget(self.record_list)
        right = QtWidgets.QWidget()
        panes.addWidget(right)
        panes.setStretchFactor(1, 1)
        body = QtWidgets.QVBoxLayout(right)
        self.description = QtWidgets.QLabel()
        self.description.setWordWrap(True)
        body.addWidget(self.description)
        playback = QtWidgets.QHBoxLayout()
        body.addLayout(playback)
        self.play = QtWidgets.QPushButton('Відтворити')
        self.pause = QtWidgets.QPushButton('Пауза')
        playback.addWidget(self.play)
        playback.addWidget(self.pause)
        self.seek = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        playback.addWidget(self.seek)
        self.position = QtWidgets.QLabel('0.000 с')
        playback.addWidget(self.position)
        self.wave = pg.PlotWidget(title='Waveform — seconds / amplitude')
        self.wave.setMaximumHeight(145)
        body.addWidget(self.wave)
        self.spectrum = pg.PlotWidget(title='Spectrogram — seconds / Hz; relative dB')
        self.spectrum.setMaximumHeight(180)
        body.addWidget(self.spectrum)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText('Пошук категорії: назва / MID / індекс')
        body.addWidget(self.search)
        self.table = QtWidgets.QTableWidget(522, 5)
        self.table.setHorizontalHeaderLabels(['Index', 'MID', 'Category', 'Original', 'Reviewed'])
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for index, row in enumerate(self.classes):
            for column, value in enumerate((row['index'], row['mid'], row['display_name'], 'Unknown')):
                item = QtWidgets.QTableWidgetItem(str(value))
                item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(index, column, item)
            state = QtWidgets.QComboBox()
            state.addItems(STATES)
            self.table.setCellWidget(index, 4, state)
        body.addWidget(self.table, 1)
        self.events = QtWidgets.QTableWidget(0, 4)
        self.events.setHorizontalHeaderLabels(['Class index', 'Start (s)', 'End (s)', 'State'])
        self.events.setMaximumHeight(110)
        body.addWidget(self.events)
        event_controls = QtWidgets.QHBoxLayout()
        body.addLayout(event_controls)
        add_event = QtWidgets.QPushButton('Додати інтервал')
        remove_event = QtWidgets.QPushButton('Прибрати інтервал')
        event_controls.addWidget(add_event)
        event_controls.addWidget(remove_event)
        self.comments = QtWidgets.QLineEdit()
        self.comments.setPlaceholderText('Коментар до анотації')
        body.addWidget(self.comments)
        review_controls = QtWidgets.QHBoxLayout()
        body.addLayout(review_controls)
        self.reviewer = QtWidgets.QLineEdit()
        self.reviewer.setPlaceholderText('Ідентифікатор анотатора')
        review_controls.addWidget(self.reviewer)
        self.status = QtWidgets.QComboBox()
        self.status.addItems(['pending', 'reviewed', 'flagged'])
        review_controls.addWidget(self.status)
        self.save_button = QtWidgets.QPushButton('Зберегти')
        review_controls.addWidget(self.save_button)
        self.export_button = QtWidgets.QPushButton('Експорт JSON / CSV')
        review_controls.addWidget(self.export_button)
        self.message = QtWidgets.QLabel()
        body.addWidget(self.message)
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.player.durationChanged.connect(lambda duration: self.seek.setRange(0, duration))
        self.player.positionChanged.connect(self.update_position)
        self.player.errorOccurred.connect(lambda error, text: self.message.setText('Playback error: ' + text))
        self.play.clicked.connect(self.player.play)
        self.pause.clicked.connect(self.player.pause)
        self.seek.sliderMoved.connect(self.player.setPosition)
        self.split.currentTextChanged.connect(self.load_split)
        self.category_filter.currentTextChanged.connect(self.filter_records)
        self.class_filter.currentIndexChanged.connect(self.filter_records)
        self.status_filter.currentTextChanged.connect(self.filter_records)
        self.record_list.currentItemChanged.connect(self.load_record)
        self.search.textChanged.connect(self.filter_classes)
        self.save_button.clicked.connect(self.save_current)
        self.export_button.clicked.connect(self.export_dialog)
        add_event.clicked.connect(self.add_event)
        remove_event.clicked.connect(lambda: self.events.removeRow(self.events.currentRow()) if self.events.currentRow() >= 0 else None)
        self.load_split(self.split.currentText())

    def update_position(self, position):
        self.seek.setValue(position)
        self.position.setText(f'{position / 1000:.3f} с')

    def load_split(self, split):
        if self.current and not self.save_current():
            self.split.blockSignals(True)
            self.split.setCurrentText(self.active_split)
            self.split.blockSignals(False)
            return
        manifest_path = self.directory / f'{split}-manifest.json'
        manifest = read(manifest_path)
        if manifest['class_map_sha256'] != self.mapping['canonical_sha256']:
            raise ValueError('Class map lock mismatch')
        self.manifest_hash = sha(manifest_path)
        self.active_split = split
        self.current = None
        self.records = {row['record_id']: row for row in manifest['records']}
        self.review_path = self.review_directory / f'{split}-reviews.json'
        if self.review_path.exists():
            saved = read(self.review_path)
            if saved['manifest_sha256'] != self.manifest_hash or saved['class_map_sha256'] != self.mapping['canonical_sha256']:
                raise ValueError('Review provenance lock mismatch')
            self.annotations = saved['annotations']
            for record_id, annotation in self.annotations.items():
                validate_annotation(annotation, self.records[record_id])
        else:
            self.annotations = {}
        self.category_filter.blockSignals(True)
        self.category_filter.clear()
        self.category_filter.addItem('all source categories')
        self.category_filter.addItems(sorted({row['source_category'] for row in self.records.values()}))
        self.category_filter.blockSignals(False)
        self.filter_records()

    def filter_records(self, *args):
        if self.current and not self.save_current():
            return
        self.current = None
        self.record_list.clear()
        for record_id, row in self.records.items():
            annotation = self.annotations.get(record_id, initial_annotation(row))
            if self.category_filter.currentIndex() > 0 and row['source_category'] != self.category_filter.currentText():
                continue
            if self.status_filter.currentIndex() > 0 and annotation['status'] != self.status_filter.currentText():
                continue
            category = self.class_filter.currentData()
            if category is not None and annotation['clip_states'][category] != 'Positive':
                continue
            item = QtWidgets.QListWidgetItem(f"{record_id} — {row['source_category']} [{annotation['status']}]")
            item.setData(QtCore.Qt.ItemDataRole.UserRole, record_id)
            self.record_list.addItem(item)
        reviewed = sum(row['status'] == 'reviewed' for row in self.annotations.values())
        self.progress.setText(f'{reviewed}/{len(self.records)} reviewed')
        if self.record_list.count():
            self.record_list.setCurrentRow(0)

    def load_record(self, item, previous=None):
        if item is None:
            return
        if self.current and not self.save_current():
            self.record_list.blockSignals(True)
            self.record_list.setCurrentItem(previous)
            self.record_list.blockSignals(False)
            return
        self.current = item.data(QtCore.Qt.ItemDataRole.UserRole)
        record = self.records[self.current]
        path = (self.directory / record['path']).resolve()
        if not path.is_relative_to(self.directory.resolve()) or sha(path) != record['sha256']:
            raise ValueError('Audio integrity/path check failed')
        annotation = self.annotations.get(self.current, initial_annotation(record))
        self.player.stop()
        self.player.setSource(QtCore.QUrl.fromLocalFile(str(path)))
        audio, rate = sf.read(path, always_2d=True)
        mono = audio.mean(axis=1)
        self.wave.clear()
        stride = max(1, len(mono) // 20000)
        self.wave.plot(np.arange(0, len(mono), stride) / rate, mono[::stride])
        frequencies, times, spectrum = signal.spectrogram(mono, rate, nperseg=512, noverlap=384)
        self.spectrum.clear()
        image = pg.ImageItem(10 * np.log10(np.maximum(spectrum.T, 1e-12)))
        self.spectrum.addItem(image)
        image.setRect(QtCore.QRectF(0, 0, len(mono) / rate, rate / 2))
        self.spectrum.setRange(xRange=(0, len(mono) / rate), yRange=(0, rate / 2))
        self.description.setText(f"{record['record_id']} | {record['source_category']} | {len(mono)/rate:.3f} с | {rate} Hz | {record['license']}\nOriginal: {record['original_annotation']['provenance']}")
        for index, state in enumerate(annotation['clip_states']):
            self.table.item(index, 3).setText(record['original_annotation']['clip_states'][index])
            self.table.cellWidget(index, 4).setCurrentText(state)
        self.events.setRowCount(0)
        for event in annotation['events']:
            self.add_event(event)
        self.comments.setText(annotation['comments'])
        self.reviewer.setText(annotation.get('reviewer', ''))
        self.status.setCurrentText(annotation['status'])
        self.message.setText('')

    def filter_classes(self, query):
        query = query.casefold().strip()
        for index, row in enumerate(self.classes):
            self.table.setRowHidden(index, query not in f"{row['index']} {row['mid']} {row['display_name']}".casefold())

    def add_event(self, event=None):
        if not isinstance(event, dict):
            event = dict(index=max(self.table.currentRow(), 0), start=self.player.position()/1000,
                         end=min(self.player.position()/1000 + .2, self.records[self.current]['acoustics']['duration_seconds']), state='Positive')
        row = self.events.rowCount()
        self.events.insertRow(row)
        for column, key in enumerate(('index', 'start', 'end', 'state')):
            self.events.setItem(row, column, QtWidgets.QTableWidgetItem(str(event[key])))

    def collect(self):
        events = []
        for row in range(self.events.rowCount()):
            values = [self.events.item(row, col).text() for col in range(4)]
            events.append(dict(index=int(values[0]), start=float(values[1]), end=float(values[2]), state=values[3]))
        return dict(record_id=self.current, clip_states=[self.table.cellWidget(index, 4).currentText() for index in range(522)],
                    events=events, comments=self.comments.text(), status=self.status.currentText(), reviewer=self.reviewer.text())

    def save_current(self):
        if not self.current:
            return True
        try:
            annotation = self.collect()
            validate_annotation(annotation, self.records[self.current])
            updated = dict(self.annotations, **{self.current: annotation})
            save_review(self.review_path, updated, self.records, self.mapping['canonical_sha256'], self.manifest_hash)
            self.annotations = updated
            reviewed = sum(row['status'] == 'reviewed' for row in updated.values())
            self.progress.setText(f'{reviewed}/{len(self.records)} reviewed')
            self.message.setText('Збережено окремо від оригінальної розмітки')
            return True
        except (ValueError, OSError, AttributeError) as error:
            self.message.setText('Не збережено: ' + str(error))
            return False

    def export_dialog(self):
        if not self.save_current():
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Експорт', str(self.review_directory / 'export.json'), 'JSON (*.json);;CSV (*.csv)')
        if path:
            try:
                export_reviews(path, self.annotations, dict(class_map_sha256=self.mapping['canonical_sha256'], manifest_sha256=self.manifest_hash))
                self.message.setText('Експортовано: ' + path)
            except OSError as error:
                self.message.setText('Помилка експорту: ' + str(error))

    def closeEvent(self, event):
        if self.save_current():
            self.player.stop()
            event.accept()
        else:
            event.ignore()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout-review', action='store_true', help='Separate final-holdout manual annotation session')
    args = parser.parse_args()
    app = QtWidgets.QApplication(sys.argv[:1])
    window = AnnotationWindow(holdout=args.holdout_review)
    window.show()
    sys.exit(app.exec())
