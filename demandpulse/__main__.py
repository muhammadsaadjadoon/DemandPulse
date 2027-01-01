"""python -m demandpulse [file]"""

from __future__ import annotations

import sys


def main() -> int:
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from .app import theme
    from .app.window import Window

    if sys.platform == "win32":  # its own icon in the task bar, not Python's
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MuhammadSaadJadoon.DemandPulse")
    app = QApplication(sys.argv)
    app.setApplicationName("DemandPulse")
    app.setStyle("Fusion")
    app.setWindowIcon(QIcon(str(theme.ASSETS / "logo.png")))
    theme.load_fonts()
    from PySide6.QtCore import QSettings

    settings = QSettings("Muhammad Saad Jadoon", "DemandPulse")
    theme.apply(app, str(settings.value("theme", "dark")))
    window = Window(settings)
    window.show()
    files = [a for a in app.arguments()[1:] if not a.startswith("-")]
    if files:
        QTimer.singleShot(0, lambda: window.open_path(files[0]))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
