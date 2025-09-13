from PySide6 import QtWidgets
from atlas.ui.main_window import MainWindow

def _load_qss(app):
    try:
        from importlib.resources import files
        qss = (files('atlas.ui') / 'theme.qss').read_text(encoding='utf-8')
        app.setStyleSheet(qss)
    except Exception:
        import os
        p = os.path.join(os.path.dirname(__file__), 'ui', 'theme.qss')
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8') as f:
                app.setStyleSheet(f.read())

def main():
    import sys
    app = QtWidgets.QApplication(sys.argv)
    _load_qss(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
