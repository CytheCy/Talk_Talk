"""Client-side window controls using bundled Lucide icons (see assets/lucide/LICENSE)."""

from pathlib import Path

from PySide6.QtCore import QEvent, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMenuBar, QToolButton, QWidget


class FramelessWindow(QWidget):
    """Keep native compositor resizing around a window without system decorations."""

    def __init__(self):
        super().__init__()
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.setMouseTracking(True)
        QApplication.instance().installEventFilter(self)
        self._resize_cursor_widget = None

    def toggle_maximized(self):
        self.showNormal() if self.isMaximized() else self.showMaximized()

    def resize_edges(self, position):
        edges = Qt.Edge(0)
        if not self.isMaximized() and not self.isFullScreen():
            if position.x() < 6:
                edges |= Qt.Edge.LeftEdge
            elif position.x() >= self.width() - 6:
                edges |= Qt.Edge.RightEdge
            if position.y() < 6:
                edges |= Qt.Edge.TopEdge
            elif position.y() >= self.height() - 6:
                edges |= Qt.Edge.BottomEdge
        return edges

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress):
            if isinstance(watched, QWidget) and watched.window() is self:
                edges = self.resize_edges(self.mapFromGlobal(event.globalPosition().toPoint()))
                if event.type() == QEvent.Type.MouseButtonPress:
                    if edges and event.button() == Qt.MouseButton.LeftButton:
                        if self.windowHandle().startSystemResize(edges):
                            return True
                else:
                    if self._resize_cursor_widget is not None:
                        self._resize_cursor_widget.unsetCursor()
                        self._resize_cursor_widget = None
                    if edges:
                        horizontal = edges & (Qt.Edge.LeftEdge | Qt.Edge.RightEdge)
                        vertical = edges & (Qt.Edge.TopEdge | Qt.Edge.BottomEdge)
                        if horizontal and vertical:
                            diagonal = edges in (Qt.Edge.TopEdge | Qt.Edge.LeftEdge,
                                                 Qt.Edge.BottomEdge | Qt.Edge.RightEdge)
                            cursor = Qt.CursorShape.SizeFDiagCursor if diagonal else Qt.CursorShape.SizeBDiagCursor
                        else:
                            cursor = Qt.CursorShape.SizeHorCursor if horizontal else Qt.CursorShape.SizeVerCursor
                        watched.setCursor(cursor)
                        self._resize_cursor_widget = watched
        return super().eventFilter(watched, event)


class WindowMenuBar(QMenuBar):
    """Menus, a draggable title area, and accessible window buttons in one row."""

    def __init__(self, window):
        super().__init__(window)
        self.setNativeMenuBar(False)
        self.setMouseTracking(True)
        self.title = title = QLabel(window.windowTitle(), self)
        title.setContentsMargins(8, 0, 16, 0)
        title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setCornerWidget(title, Qt.Corner.TopLeftCorner)
        self.controls = controls = QWidget(self)
        layout = QHBoxLayout(controls)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.minimize_button = self.make_button('Minimize', 'minus', window.showMinimized)
        self.maximize_button = self.make_button('Maximize', 'square', window.toggle_maximized)
        self.close_button = self.make_button('Close', 'x', window.close)
        self.close_button.setObjectName('windowCloseButton')
        self.close_button.setStyleSheet('QToolButton:hover { background-color: #c42b1c; }')
        for button in (self.minimize_button, self.maximize_button, self.close_button):
            layout.addWidget(button)
        self.setCornerWidget(controls, Qt.Corner.TopRightCorner)
        window.installEventFilter(self)

    def make_button(self, label, icon, callback):
        button = QToolButton(self)
        button.setAutoRaise(True)
        button.setFixedSize(40, 32)
        button.setIconSize(QSize(18, 18))
        button.setToolTip(label)
        button.setAccessibleName(label)
        button.setProperty('lucideIcon', icon)
        button.clicked.connect(callback)
        self.update_icon(button)
        return button

    def update_icon(self, button):
        path = Path(__file__).parent / 'assets' / 'lucide' / (button.property('lucideIcon') + '.svg')
        svg = path.read_text().replace('currentColor', button.palette().buttonText().color().name())
        pixmap = QPixmap(button.iconSize() * self.devicePixelRatioF())
        pixmap.setDevicePixelRatio(self.devicePixelRatioF())
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        # The painter already applies the pixmap's device pixel ratio.
        QSvgRenderer(svg.encode()).render(painter, QRectF(0, 0, button.iconSize().width(), button.iconSize().height()))
        painter.end()
        button.setIcon(QIcon(pixmap))

    def eventFilter(self, watched, event):
        if watched is self.window() and event.type() in (
                QEvent.Type.WindowStateChange, QEvent.Type.PaletteChange):
            maximized = watched.isMaximized()
            label = 'Restore' if maximized else 'Maximize'
            self.maximize_button.setToolTip(label)
            self.maximize_button.setAccessibleName(label)
            self.maximize_button.setProperty('lucideIcon', 'copy' if maximized else 'square')
            for button in (self.minimize_button, self.maximize_button, self.close_button):
                self.update_icon(button)
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and not self.actionAt(event.position().toPoint()):
            if self.window().windowHandle().startSystemMove():
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and not self.actionAt(event.position().toPoint()):
            self.window().toggle_maximized()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)
