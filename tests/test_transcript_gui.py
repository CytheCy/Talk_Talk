"""Transcript navigation with the real Qt player and a silent local recording."""
import os
from pathlib import Path
import tempfile
import unittest
import wave

from auk_local.pipeline import Event, Pipeline

try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QSignalSpy, QTest
    from PySide6.QtWidgets import QApplication
    from auk_local.filler_gui import FillerTab
    from auk_local.pause_gui import PauseTab
except ModuleNotFoundError as exc:
    if exc.name != 'PySide6':
        raise
    raise unittest.SkipTest('PySide6 is required for GUI tests') from exc


class TranscriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pipeline = Pipeline(root / 'pipeline.json')
        self.source = root / 'input.wav'
        with wave.open(str(self.source), 'wb') as audio:
            audio.setparams((1, 2, 16000, 0, 'NONE', ''))
            audio.writeframes(bytes(16000 * 2 * 10))

    def review(self, tab_type, events):
        tab = tab_type(self.pipeline)
        self.addCleanup(tab.deleteLater)
        tab.audio = dict(id='input', path=str(self.source), duration=10)
        tab.wave.duration = 10
        tab.wave.span = 2
        tab.events = events
        words = [dict(id=str(i), text=text, start=t, end=t+.25)
                 for i, (text, t) in enumerate([('know', 0), ('you', 6), ('know', 6.5)])]
        self.pipeline.data['transcript'] = dict(source_id='input', words=words)
        tab.refresh()
        tab.show()
        self.app.processEvents()
        return tab

    def double_click_last_word(self, tab):
        view = tab.transcript_view
        cursor = view.textCursor()
        cursor.setPosition(len('know you k'))
        pos = view.cursorRect(cursor).center()
        self.assertEqual(view.anchorAt(pos), 'word:2')
        moved = QSignalSpy(tab.player.positionChanged)
        QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        if not moved.count():
            self.assertTrue(moved.wait(3000))
        self.assertEqual(tab.player.position(), 6500)
        self.assertEqual(tab.wave.cursor, 6.5)
        self.assertLessEqual(tab.wave.offset, tab.wave.cursor)
        self.assertLess(tab.wave.cursor, tab.wave.offset + tab.wave.span)
        self.assertEqual(tab.seek_slider.value(), 65000)

    def test_phrase_selection_does_not_override_word_position(self):
        phrase = Event('input', 'Filler phrases', 6, 6.75, word_ids=['1', '2'])
        tab = self.review(FillerTab, [phrase])
        self.double_click_last_word(tab)
        self.assertEqual(tab.selected_event(), phrase)

    def test_nearby_pause_does_not_override_word_position(self):
        pause = Event('input', 'Pause', 6.8, 8, stage='pauses', target_duration=.5)
        tab = self.review(PauseTab, [pause])
        self.double_click_last_word(tab)
        self.assertEqual(tab.selected_event(), pause)

    def test_word_outside_zoomed_waveform(self):
        tab = self.review(FillerTab, [])
        self.double_click_last_word(tab)
        self.assertEqual(tab.wave.span, 2)

        # A subsequent jump on the loaded source should seek without reloading it.
        view = tab.transcript_view
        cursor = view.textCursor()
        cursor.setPosition(1)
        source_changes = QSignalSpy(tab.player.sourceChanged)
        QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton,
                           pos=view.cursorRect(cursor).center())
        self.assertEqual(source_changes.count(), 0)
        self.assertEqual(tab.player.position(), 0)
        self.assertEqual(tab.wave.offset, 0)
