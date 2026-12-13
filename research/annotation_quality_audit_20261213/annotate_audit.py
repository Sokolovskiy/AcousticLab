"""Queue/scoped-review adapter for the existing blind annotation desktop GUI."""
from __future__ import annotations

import argparse
import copy
import sys
from datetime import datetime, timezone
from pathlib import Path

from audit import HERE, ROOT, SOURCE, inputs, read, sha
from reviews import PROTOCOL, atomic, export_version, metrics, save, validate

sys.path.insert(0, str(ROOT / 'research/independent_audio_dataset_expansion_20261213'))
import annotate_expansion as adapter
legacy = adapter.legacy
QtCore, QtWidgets = legacy.QtCore, legacy.QtWidgets


class AnnotationWindow(adapter.AnnotationWindow):
    def __init__(self, queue=HERE / 'review-queue.json', review_directory=None):
        self.queue_path = Path(queue)
        self.queue = read(queue)
        self.queue_hash = sha(queue)
        self.queue_rows = {r['record_id']: r for r in self.queue['records']}
        if any(r['split'] not in ('development', 'validation') for r in self.queue_rows.values()):
            raise ValueError('Holdout forbidden')
        locks = read(HERE / 'input-locks.json')
        if self.queue_hash != locks['queue_sha256']:
            raise ValueError('Queue lock mismatch')
        for name, digest in locks['manifests'].items():
            if sha(SOURCE / name) != digest:
                raise ValueError('Parent manifest changed')
        if sha(SOURCE / 'class-mapping.json') != locks['class_mapping_sha256']:
            raise ValueError('Class mapping changed')
        self.ready = False
        self.switching = False
        super().__init__(directory=SOURCE, review_directory=review_directory or HERE / 'local-review/default')
        self.setWindowTitle('AcousticLab — Annotation Quality Audit — Development / Validation')
        form = QtWidgets.QHBoxLayout()
        self.centralWidget().layout().insertLayout(2, form)
        form.addWidget(QtWidgets.QLabel('Перевірені індекси (через кому):'))
        self.scope = QtWidgets.QLineEdit()
        form.addWidget(self.scope)
        self.listened = QtWidgets.QCheckBox('Прослухано весь запис')
        form.addWidget(self.listened)
        self.original_details = QtWidgets.QPlainTextEdit()
        self.original_details.setReadOnly(True)
        self.original_details.setMaximumHeight(90)
        self.wave.setMaximumHeight(110)
        self.spectrum.setMaximumHeight(140)
        self.table.setMinimumHeight(170)
        self.events.setMaximumHeight(90)
        self.original_details.setMaximumHeight(65)
        self.centralWidget().layout().insertWidget(3, self.original_details)
        self.ready = True
        self.update_extra()
        self.export_button.clicked.disconnect()
        self.export_button.clicked.connect(self.export_dialog)
        self.export_button.setText('Експорт перевірених JSON')
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(5000)
        self.timer.timeout.connect(self.save_current)
        self.timer.start()
        self.restore_cursor()

    def filter_records(self, *args):
        self.records = {rid: row for rid, row in self.records.items() if rid in self.queue_rows}
        super().filter_records(*args)

    def load_record(self, item, previous=None):
        if item is None:
            return
        if self.current and not self.save_current():
            self.record_list.blockSignals(True)
            self.record_list.setCurrentItem(previous)
            self.record_list.blockSignals(False)
            return
        self.switching = True
        try:
            super().load_record(item, previous)
        finally:
            self.switching = False
        self.update_extra()

    def update_extra(self):
        if not self.ready or not self.current:
            return
        annotation = self.annotations.get(self.current, {})
        self.scope.setText(','.join(map(str, annotation.get('review_scope', self.queue_rows[self.current]['review_scope']))))
        self.listened.setChecked(annotation.get('full_clip_listened', False))
        row = self.records[self.current]
        import json
        self.original_details.setPlainText('Вихідні мітки (незмінні):\n' +
            json.dumps(dict(canonical={k: v for k, v in row['original_annotation'].items() if k != 'clip_states'},
                            source=row.get('source_original_annotation', row['original_annotation'].get('source_label'))),
                       ensure_ascii=False, indent=2))

    def collect(self):
        annotation = super().collect()
        original = self.records[self.current]['original_annotation']['events']
        for event in annotation['events']:
            matched = next((e for e in original if all(e[k] == event[k] for k in ('index', 'start', 'end', 'state'))), None)
            if matched:
                event.update(copy.deepcopy(matched))
        annotation['review_scope'] = [int(v.strip()) for v in self.scope.text().split(',') if v.strip()]
        annotation['protocol_version'] = PROTOCOL
        annotation['full_clip_listened'] = self.listened.isChecked()
        previous = self.annotations.get(self.current, {})
        comparable = {k: v for k, v in previous.items() if k != 'reviewed_at'}
        annotation['reviewed_at'] = previous.get('reviewed_at') if comparable == annotation else datetime.now(timezone.utc).isoformat()
        return annotation

    def save_current(self):
        if not self.ready or self.switching or not self.current:
            return True
        try:
            annotation = self.collect()
            validate(annotation, self.records[self.current])
            self.annotations = save(self.review_path, annotation, self.records, self.manifest_hash,
                                    self.mapping['canonical_sha256'], self.queue_hash)
            annotations = {}
            for split in ('development', 'validation'):
                path = self.review_directory / f'{split}-reviews.json'
                if path.exists():
                    annotations.update(read(path)['annotations'])
            reviewed = sum(a['status'] == 'reviewed' for a in annotations.values())
            flagged = sum(a['status'] == 'flagged' for a in annotations.values())
            atomic(self.review_directory / 'annotation-progress.json', dict(queued=len(self.queue_rows), reviewed=reviewed,
                   flagged=flagged, pending=len(self.queue_rows)-reviewed-flagged))
            atomic(self.review_directory / 'cursor.json', dict(split=self.active_split, record_id=self.current))
            self.progress.setText(f'{reviewed}/{len(self.queue_rows)} reviewed; {flagged} flagged')
            self.message.setText('Автоматично збережено; історія та оригінали окремі')
            return True
        except (ValueError, OSError, AttributeError, KeyError) as error:
            self.message.setText('Не збережено: ' + str(error))
            return False

    def restore_cursor(self):
        path = self.review_directory / 'cursor.json'
        if not path.exists():
            return
        cursor = read(path)
        self.split.setCurrentText(cursor['split'])
        for i in range(self.record_list.count()):
            if self.record_list.item(i).data(QtCore.Qt.ItemDataRole.UserRole) == cursor['record_id']:
                self.record_list.setCurrentRow(i)
                break

    def export_dialog(self):
        if not self.save_current():
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Нова версія перевіреної розмітки', str(self.review_directory / 'human-overlay.json'), 'JSON (*.json)')
        if path:
            try:
                export_session(self.review_directory, path)
                self.message.setText('Експортовано новий overlay: ' + path)
            except (ValueError, OSError) as error:
                self.message.setText(str(error))


def export_session(directory, output):
    mapping, rows = inputs()
    queue = read(HERE / 'review-queue.json')
    allowed = {r['record_id'] for r in queue['records']}
    records = {r['record_id']: r for r in rows if r['record_id'] in allowed}
    annotations = {}
    locks = read(HERE / 'input-locks.json')
    if sha(HERE / 'review-queue.json') != locks['queue_sha256']:
        raise ValueError('Queue changed')
    for name, digest in locks['manifests'].items():
        if sha(SOURCE / name) != digest:
            raise ValueError('Source changed')
    for split in ('development', 'validation'):
        path = Path(directory) / f'{split}-reviews.json'
        if path.exists():
            session = read(path)
            if session['queue_sha256'] != locks['queue_sha256'] or session['manifest_sha256'] != locks['manifests'][f'{split}-manifest.json'] or session['class_map_sha256'] != mapping['canonical_sha256']:
                raise ValueError('Export provenance lock mismatch')
            annotations.update(session['annotations'])
    return export_version(output, annotations, records, locks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--queue', type=Path, default=HERE / 'review-queue.json')
    parser.add_argument('--review-directory', type=Path, default=HERE / 'local-review/default')
    parser.add_argument('--export', type=Path)
    args = parser.parse_args()
    if args.export:
        print(export_session(args.review_directory, args.export))
    else:
        app = QtWidgets.QApplication(sys.argv[:1])
        window = AnnotationWindow(args.queue, args.review_directory)
        window.show()
        sys.exit(app.exec())
