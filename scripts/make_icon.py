"""Draws the app icon files from assets/logo.svg."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

A = Path(__file__).resolve().parents[1] / "demandpulse" / "assets"
app = QGuiApplication([])
svg = QSvgRenderer(str(A / "logo.svg"))


def draw(size: int) -> QImage:
    im = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    im.fill(Qt.GlobalColor.transparent)
    p = QPainter(im)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    svg.render(p, QRectF(0, 0, size, size))
    p.end()
    return im


draw(512).save(str(A / "logo.png"))
draw(256).save(str(A / "logo.ico"))
