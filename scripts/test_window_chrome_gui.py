"""Offscreen checks for the desktop window's custom menu bar and controls."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QPoint, QProcess, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from auk_local.gui import Window

app = QApplication.instance() or QApplication([])


class WindowChromeGUI(unittest.TestCase):
    def setUp(self):
        state = tempfile.TemporaryDirectory()
        self.addCleanup(state.cleanup)
        environment = patch.dict(os.environ, {'XDG_STATE_HOME': state.name, 'XDG_CONFIG_HOME': state.name})
        environment.start()
        self.addCleanup(environment.stop)
        self.window = Window()
        self.addCleanup(self.window.close)
        self.window.show()
        app.processEvents()
        self.bar = self.window.menu_bar

    def test_controls_and_existing_close_guard(self):
        self.assertTrue(self.window.windowFlags() & Qt.WindowType.FramelessWindowHint)
        self.assertEqual([a.text() for a in self.bar.actions()], ['&File', '&Settings'])
        for button in (self.bar.minimize_button, self.bar.maximize_button, self.bar.close_button):
            self.assertFalse(button.icon().isNull())
            self.assertTrue(button.isVisible())
        QTest.mouseClick(self.bar.maximize_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        self.assertTrue(self.window.isMaximized())
        self.assertEqual(self.bar.maximize_button.accessibleName(), 'Restore')
        QTest.mouseClick(self.bar.maximize_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        self.assertFalse(self.window.isMaximized())
        self.assertEqual(self.bar.maximize_button.accessibleName(), 'Maximize')
        QTest.mouseClick(self.bar.minimize_button, Qt.MouseButton.LeftButton)
        self.assertTrue(self.window.isMinimized())
        self.window.showNormal()
        app.processEvents()
        with patch.object(self.window.process, 'state', return_value=QProcess.ProcessState.Running):
            QTest.mouseClick(self.bar.close_button, Qt.MouseButton.LeftButton)
            self.assertTrue(self.window.isVisible())
            self.assertIn('Cancel the active job', self.window.status.text())
        QTest.mouseClick(self.bar.close_button, Qt.MouseButton.LeftButton)
        self.assertFalse(self.window.isVisible())

    def test_drag_resize_and_double_click(self):
        blank = QPoint(self.bar.width() // 2, self.bar.height() // 2)
        handle = self.window.windowHandle()
        with patch.object(handle, 'startSystemMove', return_value=True) as move:
            QTest.mousePress(self.bar, Qt.MouseButton.LeftButton, pos=blank)
            QTest.mouseRelease(self.bar, Qt.MouseButton.LeftButton, pos=blank)
            move.assert_called_once()
        with patch.object(handle, 'startSystemResize', return_value=True) as resize:
            QTest.mousePress(self.window, Qt.MouseButton.LeftButton, pos=QPoint(1, 100))
            QTest.mouseRelease(self.window, Qt.MouseButton.LeftButton, pos=QPoint(1, 100))
            resize.assert_called_once_with(Qt.Edge.LeftEdge)
        QTest.mouseDClick(self.bar, Qt.MouseButton.LeftButton, pos=blank)
        self.assertTrue(self.window.isMaximized())
        self.assertFalse(self.window.resize_edges(QPoint(1, 1)))
        QTest.mouseDClick(self.bar, Qt.MouseButton.LeftButton, pos=blank)
        self.assertFalse(self.window.isMaximized())

    def test_icons_fit_their_canvas(self):
        buttons = (self.bar.minimize_button, self.bar.maximize_button,
                   self.bar.close_button, self.window.panel_toggle)
        for maximized in (False, True):
            if maximized:
                self.window.showMaximized()
                app.processEvents()
            for button in buttons:
                with self.subTest(icon=button.accessibleName(), maximized=maximized):
                    rendered = button.icon().pixmap(button.iconSize(), self.window.devicePixelRatioF()).toImage()
                    pixels = [(x, y) for y in range(rendered.height())
                              for x in range(rendered.width())
                              if rendered.pixelColor(x, y).alpha() > 127]
                    self.assertTrue(pixels)
                    left = min(x for x, y in pixels)
                    right = rendered.width() - 1 - max(x for x, y in pixels)
                    top = min(y for x, y in pixels)
                    bottom = rendered.height() - 1 - max(y for x, y in pixels)
                    self.assertGreater(min(left, right, top, bottom), 0, 'Icon is clipped')
                    self.assertLessEqual(abs(left - right), 1, 'Icon is off-center horizontally')
                    self.assertLessEqual(abs(top - bottom), 1, 'Icon is off-center vertically')


if __name__ == '__main__':
    unittest.main()
