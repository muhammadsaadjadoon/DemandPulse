"""Colours, type and icons. Everything that is drawn asks this module, so both themes stay in step."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

ASSETS = Path(__file__).resolve().parents[1] / "assets"
FAMILY = "Pulse Sans"

DARK = {
    "window": "#2a2d32", "panel": "#2f3338", "canvas": "#1f2226", "raise": "#3a3f45", "line": "#41464d", "grid": "#2f3338",
    "text": "#eff0f1", "soft": "#b3b8bf", "faint": "#8b929a", "actual": "#e4e6e8", "week": "#8f969e", "weekend": "#1fb08f",
    "adaptive": "#1fb08f", "rolling": "#4c8df0", "growing": "#c2388a", "static": "#d08a10", "naive": "#8b929a", "alarm": "#ff7d6b",
    "accent": "#1fb08f", "on_accent": "#06231c", "low": "#4c8df0", "mid": "#3a3f45", "high": "#e08a2c", "seg": "#1f2226", "shade": "#ffffff",
}  # fmt: skip
LIGHT = {
    "window": "#eceef0", "panel": "#f6f7f8", "canvas": "#ffffff", "raise": "#ffffff", "line": "#d0d4d9", "grid": "#eceef0",
    "text": "#1b1e22", "soft": "#4d555e", "faint": "#69727c", "actual": "#2b3036", "week": "#97a0a9", "weekend": "#12a085",
    "adaptive": "#12a085", "rolling": "#2f6fdb", "growing": "#a01f66", "static": "#b86e00", "naive": "#7c858f", "alarm": "#cf3a26",
    "accent": "#0b7f69", "on_accent": "#ffffff", "low": "#2f6fdb", "mid": "#eceef0", "high": "#c96a00", "seg": "#dfe3e7", "shade": "#101418",
}  # fmt: skip
_now = dict(DARK)
_name = "dark"


def name() -> str:
    return _name


def col(key: str, alpha: float = 1.0) -> QColor:
    c = QColor(_now[key])
    c.setAlphaF(alpha)
    return c


def font(size: float = 10.0, weight: int = 400) -> QFont:
    """Sizes in pixels, so that the layout is the same on every screen."""
    f = QFont(FAMILY)
    f.setPixelSize(round(size))
    f.setWeight(QFont.Weight(weight))
    return f


def mix(a: str, b: str, t: float) -> QColor:
    """A colour between two named colours."""
    x, y = col(a), col(b)
    t = min(1.0, max(0.0, t))
    return QColor.fromRgbF(*(p + (q - p) * t for p, q in zip(x.getRgbF()[:3], y.getRgbF()[:3], strict=True)))


def diverge(v: float) -> QColor:
    """-1 is the low colour, 0 neutral, 1 the high colour."""
    return mix("mid", "high", v) if v >= 0 else mix("mid", "low", -v)


@lru_cache(maxsize=256)
def _icon(key: str, colour: str, off: str) -> QIcon:
    svg = (ASSETS / "icons" / f"{key}.svg").read_text(encoding="utf-8")
    icon = QIcon()
    for mode, c in ((QIcon.Mode.Normal, colour), (QIcon.Mode.Disabled, off)):
        draw = QSvgRenderer(QByteArray(svg.replace("currentColor", c).encode()))
        for scale in (1, 2):
            pix = QPixmap(QSize(20, 20) * scale)
            pix.fill(Qt.GlobalColor.transparent)
            p = QPainter(pix)
            draw.render(p, QRectF(0, 0, 20 * scale, 20 * scale))
            p.end()
            pix.setDevicePixelRatio(scale)
            icon.addPixmap(pix, mode)
    return icon


def icon(key: str, colour: str = "soft") -> QIcon:
    return _icon(key, _now[colour], _now["line"])


@lru_cache(maxsize=8)
def logo(size: int, ratio: float = 2.0) -> QPixmap:
    pix = QPixmap(round(size * ratio), round(size * ratio))
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(str(ASSETS / "logo.svg")).render(p, QRectF(0, 0, pix.width(), pix.height()))
    p.end()
    pix.setDevicePixelRatio(ratio)
    return pix


def load_fonts() -> None:
    for f in sorted((ASSETS / "fonts").glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(f))


def apply(app: QApplication, which: str) -> None:
    global _name
    _name = "light" if which == "light" else "dark"
    _now.update(LIGHT if _name == "light" else DARK)
    pal = QPalette()
    role = QPalette.ColorRole
    for r, c in (
        (role.Window, "window"), (role.Base, "canvas"), (role.AlternateBase, "panel"), (role.Button, "panel"), (role.Text, "text"),
        (role.WindowText, "text"), (role.ButtonText, "text"), (role.ToolTipBase, "raise"), (role.ToolTipText, "text"),
        (role.Highlight, "accent"), (role.HighlightedText, "on_accent"), (role.PlaceholderText, "faint"), (role.Link, "accent"),
    ):  # fmt: skip
        pal.setColor(r, col(c))
    for r in (role.Text, role.WindowText, role.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, r, col("faint"))
    if hasattr(app.styleHints(), "setColorScheme"):  # the title bar follows, where the system allows it
        app.styleHints().setColorScheme(Qt.ColorScheme.Light if _name == "light" else Qt.ColorScheme.Dark)
    app.setPalette(pal)
    app.setFont(font(14))
    app.setStyleSheet(_sheet())


def _sheet() -> str:
    t = _now
    arrow = (ASSETS / "icons" / f"chevron-{_name}.svg").as_posix()
    return f"""
* {{ font-family: "{FAMILY}"; font-size: 14px; color: {t["text"]}; }}
QMainWindow, QDialog {{ background: {t["window"]}; }}
QToolTip {{ background: {t["raise"]}; color: {t["text"]}; border: 1px solid {t["line"]}; padding: 6px 9px; }}
QMenuBar {{ background: {t["window"]}; padding: 3px 8px; }}
QMenuBar::item {{ padding: 5px 11px; border-radius: 5px; background: transparent; }}
QMenuBar::item:selected {{ background: {t["raise"]}; }}
QMenu {{ background: {t["panel"]}; border: 1px solid {t["line"]}; padding: 6px; }}
QMenu::item {{ padding: 7px 34px 7px 14px; border-radius: 5px; }}
QMenu::item:selected {{ background: {t["accent"]}; color: {t["on_accent"]}; }}
QMenu::item:disabled {{ color: {t["faint"]}; }}
QMenu::separator {{ height: 1px; background: {t["line"]}; margin: 6px 8px; }}
#bar {{ background: {t["window"]}; border-bottom: 1px solid {t["line"]}; }}
#canvas, #canvas QScrollArea, #canvas QWidget#page {{ background: {t["canvas"]}; }}
#inspector {{ background: {t["panel"]}; border-left: 1px solid {t["line"]}; }}
#inspector QScrollArea, #inspector QWidget#body {{ background: {t["panel"]}; border: 0; }}
#film {{ background: {t["window"]}; border-top: 1px solid {t["line"]}; }}
#status {{ background: {t["window"]}; border-top: 1px solid {t["line"]}; }}
#status QLabel {{ color: {t["soft"]}; font-size: 13px; }}
QLabel {{ background: transparent; }}
QLabel[kind="h1"] {{ font-size: 25px; font-weight: 700; }}
QLabel[kind="h2"] {{ font-size: 17px; font-weight: 700; }}
QLabel[kind="h3"] {{ font-size: 14px; font-weight: 600; }}
QLabel[kind="soft"] {{ color: {t["soft"]}; }}
QLabel[kind="small"] {{ color: {t["soft"]}; font-size: 13px; }}
QLabel[kind="warn"] {{ color: {t["alarm"]}; }}
QFrame[kind="rule"] {{ background: {t["line"]}; max-height: 1px; border: 0; }}
QPushButton {{ background: {t["raise"]}; border: 1px solid {t["line"]}; border-radius: 6px; padding: 7px 14px; font-weight: 600; }}
QPushButton:hover {{ border-color: {t["faint"]}; }}
QPushButton:pressed {{ background: {t["line"]}; }}
QPushButton:focus, QComboBox:focus, QLineEdit:focus {{ border: 2px solid {t["accent"]}; padding-left: 13px; }}
QPushButton:disabled {{ color: {t["faint"]}; background: {t["panel"]}; }}
QPushButton[kind="main"] {{ background: {t["accent"]}; color: {t["on_accent"]}; border-color: {t["accent"]}; }}
QPushButton[kind="main"]:focus {{ border: 2px solid {t["text"]}; }}
QPushButton[kind="main"]:disabled {{ background: {t["raise"]}; color: {t["faint"]}; border-color: {t["line"]}; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 6px; }}
QToolButton:hover {{ background: {t["raise"]}; }}
QToolButton:focus {{ border-color: {t["accent"]}; }}
QToolButton:checked {{ background: {t["raise"]}; }}
#modes QPushButton {{ background: transparent; border: 0; border-bottom: 3px solid transparent; border-radius: 0; padding: 15px 15px 12px; color: {t["soft"]}; font-weight: 600; }}
#modes QPushButton:hover {{ color: {t["text"]}; }}
#modes QPushButton:checked {{ color: {t["text"]}; border-bottom-color: {t["accent"]}; }}
#modes QPushButton:disabled {{ color: {t["faint"]}; }}
#modes QPushButton:focus {{ background: {t["panel"]}; }}
QFrame#seg {{ background: {t["seg"]}; border: 1px solid {t["line"]}; border-radius: 7px; }}
QFrame#seg QPushButton {{ background: transparent; border: 0; border-radius: 5px; padding: 6px 4px; margin: 2px; color: {t["soft"]}; font-weight: 500; }}
QFrame#seg QPushButton:hover {{ color: {t["text"]}; }}
QFrame#seg QPushButton:checked {{ background: {t["raise"]}; color: {t["text"]}; font-weight: 600; }}
QFrame#seg QPushButton:focus {{ border: 1px solid {t["accent"]}; }}
QComboBox, QLineEdit {{ background: {t["canvas"]}; border: 1px solid {t["line"]}; border-radius: 6px; padding: 7px 12px; selection-background-color: {t["accent"]}; selection-color: {t["on_accent"]}; }}
QComboBox:hover, QLineEdit:hover {{ border-color: {t["faint"]}; }}
QComboBox::drop-down {{ border: 0; width: 26px; }}
QComboBox::down-arrow {{ image: url("{arrow}"); width: 15px; height: 15px; }}
QComboBox QAbstractItemView {{ background: {t["panel"]}; border: 1px solid {t["line"]}; outline: 0; padding: 4px; selection-background-color: {t["accent"]}; selection-color: {t["on_accent"]}; }}
QSlider::groove:horizontal {{ height: 4px; background: {t["line"]}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {t["accent"]}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; background: {t["text"]}; }}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: {t["accent"]}; }}
QCheckBox {{ spacing: 9px; }}
QScrollBar:vertical {{ background: transparent; width: 11px; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; }}
QScrollBar::handle {{ background: {t["line"]}; border-radius: 4px; margin: 2px; min-height: 34px; min-width: 34px; }}
QScrollBar::handle:hover {{ background: {t["faint"]}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QTableWidget, QListWidget {{ background: {t["canvas"]}; border: 1px solid {t["line"]}; border-radius: 7px; gridline-color: {t["grid"]}; outline: 0; }}
QTableWidget[kind="bare"], QListWidget[kind="bare"] {{ border: 0; }}
QTableWidget::item {{ padding: 6px 5px; }}
QListWidget::item {{ padding: 6px 10px; }}
QTableWidget::item:selected, QListWidget::item:selected {{ background: {t["raise"]}; color: {t["text"]}; }}
QHeaderView {{ background: {t["canvas"]}; }}
QHeaderView::section {{ background: {t["canvas"]}; color: {t["soft"]}; border: 0; border-bottom: 1px solid {t["line"]}; padding: 8px 8px; font-weight: 500; font-size: 13px; }}
QTableCornerButton::section {{ background: {t["canvas"]}; border: 0; }}
QProgressBar {{ background: {t["raise"]}; border: 0; border-radius: 3px; height: 6px; max-height: 6px; }}
QProgressBar::chunk {{ background: {t["accent"]}; border-radius: 3px; }}
QSplitter::handle {{ background: {t["line"]}; }}
"""


@contextmanager
def on_paper():
    """Light colours for everything drawn inside, without touching the window."""
    before = dict(_now)
    _now.update(LIGHT)
    try:
        yield
    finally:
        _now.update(before)
