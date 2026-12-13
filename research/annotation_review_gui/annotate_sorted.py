"""Display review labels by tri-state priority without changing logical class indices."""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / 'annotation_quality_audit_20261213'
sys.path.insert(0, str(AUDIT))
from annotate_audit import AnnotationWindow as AuditWindow, QtCore, QtWidgets

STATE_PRIORITY = {'Positive': 0, 'Negative': 1, 'Unknown': 2}


class AnnotationWindow(AuditWindow):
    def __init__(self, **kwargs):
        self.sort_pending = False
        self.event_sort_pending = False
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
