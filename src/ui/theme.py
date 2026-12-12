STYLE = """
QMainWindow, QDialog { background: #0b111a; color: #e7eef8; }
QScrollArea, QWidget#liveContent { background: #0b111a; }
QWidget { color: #dde7f4; font-family: 'Segoe UI'; font-size: 13px; }
QLabel { background: transparent; }
QFrame#card, QGroupBox { background: #111c29; border: 1px solid #2a3d52; border-radius: 9px; }
QGroupBox { margin-top: 14px; padding: 14px 8px 6px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 14px; color: #dce9fa; }
QPushButton { background: #1a2b3d; border: 1px solid #36516c; border-radius: 6px; padding: 8px 15px; }
QPushButton:hover { background: #243e59; border-color: #5a91ca; }
QPushButton:pressed { background: #123e6a; }
QPushButton:disabled { color: #637589; border-color: #273344; background: #141e2b; }
QPushButton#primary { background: #176541; border: 1px solid #45df9a; }
QPushButton#primary:hover { background: #208456; }
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox { background: #0e1824; border: 1px solid #334a62; border-radius: 5px; padding: 6px; }
QComboBox QAbstractItemView { background: #132337; selection-background-color: #1c5a9d; }
QTabWidget::pane { border: 0; padding-top: 8px; }
QTabBar::tab { background: #101c29; padding: 11px 19px; border-bottom: 2px solid #263b52; color: #93a8bf; }
QTabBar::tab:selected { color: #f0f6ff; background: #16395f; border-bottom-color: #469fff; }
QTableWidget { background: #0d1722; alternate-background-color: #12202e; border: 1px solid #2c4057; border-radius: 5px; gridline-color: #223346; selection-background-color: #19416b; }
QHeaderView::section { background: #1b2a3c; padding: 7px; border: 0; border-right: 1px solid #2b4057; color: #a9bed5; }
QTextEdit, QPlainTextEdit { background: #0d1722; border: 1px solid #2c4057; border-radius: 6px; padding: 7px; }
QProgressBar { background: #28384a; border: 0; border-radius: 4px; min-height: 8px; max-height: 8px; }
QProgressBar::chunk { background: #42d990; border-radius: 4px; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 28px; height: 15px; border-radius: 7px; background: #34465b; border: 1px solid #4e6075; }
QCheckBox::indicator:checked { background: #3296f9; border-color: #79bcff; }
QSlider::groove:horizontal { height: 4px; background: #2a3d52; }
QSlider::handle:horizontal { background: #50a5fa; width: 12px; margin: -4px 0; border-radius: 5px; }
QStatusBar { background: #122030; color: #a6bad0; }
QToolTip { background: #20374e; color: #eff6ff; border: 1px solid #537797; }
QScrollBar:vertical { background: #0c1723; width: 10px; }
QScrollBar::handle:vertical { background: #38516d; min-height: 20px; border-radius: 4px; }
"""
