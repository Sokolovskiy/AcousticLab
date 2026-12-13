"""Display review labels by tri-state priority without changing logical class indices."""
import argparse
import math
import sys
from pathlib import Path

import pyqtgraph as pg

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / 'annotation_quality_audit_20261213'
sys.path.insert(0, str(AUDIT))
from annotate_audit import AnnotationWindow as AuditWindow, QtCore, QtWidgets

STATE_PRIORITY = {'Positive': 0, 'Negative': 1, 'Unknown': 2}


class AnnotationWindow(AuditWindow):
    def __init__(self, **kwargs):
        self.sort_pending = False
        self.event_sort_pending = False
        self.event_region = None
        self.event_playback_bounds = None
        super().__init__(**kwargs)
        self.original_details.hide()
        button = QtWidgets.QPushButton('Порядок: Positive → Negative → Unknown')
        self.centralWidget().layout().itemAt(2).layout().addWidget(button)
        button.clicked.connect(self.sort_states)
        for index in range(self.table.rowCount()):
            self.table.cellWidget(index, 4).currentTextChanged.connect(self.schedule_sort)
        self.sort_states()
        self.table.verticalScrollBar().setValue(0)
        self.events.setColumnCount(5)
        self.events.setHorizontalHeaderLabels(['Class index', 'Start (s)', 'End (s)', 'State', 'Category'])
        self.events.horizontalHeader().moveSection(self.events.horizontalHeader().visualIndex(4), 1)
        self.events.horizontalHeader().setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.events.itemChanged.connect(self.event_index_changed)
        for row in range(self.events.rowCount()):
            self.update_event_category(row)
        self.sort_events()
        self.events.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.events.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.events.cellClicked.connect(self.seek_event)
        self.event_playback_timer = QtCore.QTimer(self)
        self.event_playback_timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.event_playback_timer.setInterval(10)
        self.event_playback_timer.timeout.connect(self.check_event_end)
        self.player.positionChanged.connect(self.check_event_end)
        self.player.playbackStateChanged.connect(self.sync_event_timer)
        self.play.clicked.connect(self.cancel_event_playback)
        self.seek.sliderMoved.connect(self.cancel_event_playback)
        # Share available height between both tables; the user can resize them with the divider.
        body = self.table.parentWidget().layout()
        table_position = body.indexOf(self.table)
        body.removeWidget(self.table)
        body.removeWidget(self.events)
        self.table.setMinimumHeight(140)
        self.events.setMaximumHeight(16777215)
        self.events.setMinimumHeight(200)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.events.verticalHeader().setDefaultSectionSize(24)
        self.review_tables = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.review_tables.addWidget(self.table)
        self.review_tables.addWidget(self.events)
        self.review_tables.setChildrenCollapsible(False)
        self.review_tables.setSizes([170, 260])
        body.insertWidget(table_position, self.review_tables, 1)

    def load_record(self, item, previous=None):
        old_record = self.current
        super().load_record(item, previous)
        if self.current != old_record:
            self.event_region = None
            self.cancel_event_playback()

    def seek_event(self, row, column=0):
        self.cancel_event_playback()
        self.player.pause()
        bounds = self.highlight_event(row, seek=True)
        if bounds is not None:
            start, end = bounds
            self.event_playback_bounds = (round(start * 1000), round(end * 1000))
            self.player.play()

    def cancel_event_playback(self, *args):
        self.event_playback_bounds = None
        if hasattr(self, 'event_playback_timer'):
            self.event_playback_timer.stop()

    def sync_event_timer(self, state):
        if self.event_playback_bounds is not None and state == self.player.PlaybackState.PlayingState:
            self.event_playback_timer.start()
        else:
            self.event_playback_timer.stop()

    def check_event_end(self, *args):
        if self.event_playback_bounds is None:
            return
        end = self.event_playback_bounds[1]
        if self.player.position() >= end:
            self.cancel_event_playback()
            self.player.pause()
            self.player.setPosition(end)

    def highlight_event(self, row, seek=False):
        try:
            start = float(self.events.item(row, 1).text())
            end = float(self.events.item(row, 2).text())
            duration = self.records[self.current]['acoustics']['duration_seconds']
            if not all(math.isfinite(value) for value in (start, end)) or not 0 <= start < end <= duration:
                raise ValueError('Invalid event bounds')
        except (ValueError, AttributeError, KeyError):
            if self.event_region is not None:
                self.wave.removeItem(self.event_region)
                self.event_region = None
            return
        if self.event_region is None:
            self.event_region = pg.LinearRegionItem(values=(start, end), movable=False,
                brush=pg.mkBrush(50, 170, 255, 65), pen=pg.mkPen(50, 170, 255, 210))
            self.event_region.setZValue(10)
            self.wave.addItem(self.event_region)
        else:
            self.event_region.setRegion((start, end))
        if seek:
            self.player.setPosition(round(start * 1000))
        return start, end

    def add_event(self, event=None):
        super().add_event(event)
        self.events.setColumnCount(5)
        self.update_event_category(self.events.rowCount() - 1)
        self.schedule_event_sort()

    def event_index_changed(self, item):
        if item.column() == 0:
            self.update_event_category(item.row())
        if item.column() == 1:
            self.schedule_event_sort()
        if item.column() in (1, 2) and item.row() == self.events.currentRow():
            if self.event_playback_bounds is not None:
                self.cancel_event_playback()
                self.player.pause()
            self.highlight_event(item.row())

    def schedule_event_sort(self):
        if not self.event_sort_pending:
            self.event_sort_pending = True
            QtCore.QTimer.singleShot(0, self.sort_events)

    def sort_events(self):
        self.event_sort_pending = False
        def start_key(row):
            try:
                value = float(self.events.item(row, 1).text())
                return value if math.isfinite(value) else math.inf, row
            except (ValueError, AttributeError):
                return math.inf, row
        header = self.events.verticalHeader()
        for visual, logical in enumerate(sorted(range(self.events.rowCount()), key=start_key)):
            current = header.visualIndex(logical)
            if current != visual:
                header.moveSection(current, visual)

    def update_event_category(self, row):
        try:
            index = int(self.events.item(row, 0).text())
            name = self.classes[index]['display_name'] if 0 <= index < len(self.classes) else 'Невідомий індекс'
        except (ValueError, AttributeError):
            name = 'Невідомий індекс'
        item = QtWidgets.QTableWidgetItem(name)
        item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
        self.events.setItem(row, 4, item)

    def update_extra(self):
        super().update_extra()
        if self.ready:
            self.sort_states()
            self.table.verticalScrollBar().setValue(0)

    def schedule_sort(self, *args):
        if not self.sort_pending:
            self.sort_pending = True
            QtCore.QTimer.singleShot(0, self.sort_states)

    def sort_states(self):
        self.sort_pending = False
        # Move visual header sections only: legacy collect/load/add_event rely on logical indices.
        order = sorted(range(self.table.rowCount()), key=lambda index:
                       (STATE_PRIORITY[self.table.cellWidget(index, 4).currentText()], index))
        header = self.table.verticalHeader()
        self.table.setUpdatesEnabled(False)
        try:
            for visual, logical in enumerate(order):
                current = header.visualIndex(logical)
                if current != visual:
                    header.moveSection(current, visual)
        finally:
            self.table.setUpdatesEnabled(True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--review-directory', type=Path, default=AUDIT / 'local-review/default')
    args = parser.parse_args()
    app = QtWidgets.QApplication(sys.argv[:1])
    window = AnnotationWindow(review_directory=args.review_directory)
    window.show()
    sys.exit(app.exec())
