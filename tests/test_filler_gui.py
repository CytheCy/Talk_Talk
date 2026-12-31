"""Filter Words setup and handoff without network or model inference."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from auk_local.pipeline import Event, Pipeline

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    from auk_local import filler_gui, unwanted_gui
except ModuleNotFoundError as exc:
    if exc.name != 'PySide6':
        raise
    raise unittest.SkipTest('PySide6 is required for GUI tests') from exc


class TranscriptionSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, XDG_CACHE_HOME=str(self.root)))
        for module in (filler_gui, unwanted_gui):
            self.enterContext(patch.object(module, 'ROOT', self.root))
        self.question = self.enterContext(patch.object(QMessageBox, 'question',
            return_value=QMessageBox.StandardButton.Yes))
        self.pipeline = Pipeline(self.root / 'pipeline.json')
        self.source = self.root / 'input.wav'
        self.source.touch()
        st = self.source.stat()
        self.pipeline.denoised(dict(path=str(self.source), id='input',
                                    stat=[st.st_size, st.st_mtime_ns, st.st_ino]))
        self.tab = filler_gui.FillerTab(self.pipeline)
        self.addCleanup(self.tab.deleteLater)
        self.start = self.enterContext(patch.object(self.tab.worker, 'start'))

    def interpreter(self, runtime):
        path = self.root / runtime / 'bin/python'
        path.parent.mkdir(parents=True)
        path.touch(mode=0o755)
        return str(path)

    def test_selection_highlights_exact_occurrence_and_survives_refresh(self):
        words = [dict(id=str(i), text=text, start=i, end=i+.5)
                 for i, text in enumerate(['um', 'well', 'um', 'okay'])]
        self.pipeline.data['transcript'] = dict(source_id='input', words=words)
        first = Event('input', 'Vocal fillers', 0, .5, text='um', word_ids=['0'])
        second = Event('input', 'Vocal fillers', 2, 2.5, text='um', word_ids=['2'])
        self.tab.events = [first, second]
        self.tab.refresh()
        view = self.tab.transcript_view
        self.tab.select_id(second.id)
        selection, = view.extraSelections()
        self.assertEqual(selection.cursor.selectedText(), 'um')
        self.assertEqual(selection.cursor.selectionStart(), len('um well '))
        self.assertEqual(selection.format.background().color().name(), '#155bb5')
        self.tab.refresh()
        selection, = view.extraSelections()
        self.assertEqual(selection.cursor.selectionStart(), len('um well '))
        self.tab.select_id(first.id)
        selection, = view.extraSelections()
        self.assertEqual(selection.cursor.selectionStart(), 0)
        self.tab.table.clearSelection()
        self.assertEqual(view.extraSelections(), [])

    def test_transcript_menu_includes_only_clicked_occurrence_and_reuses_row(self):
        self.pipeline.active['duration'] = 4
        self.tab.show()
        self.app.processEvents()
        words = [dict(id=str(i), text=text, start=i, end=i+.5, confidence=.93)
                 for i, text in enumerate(['again', 'and', 'again'])]
        self.pipeline.data['transcript'] = dict(source_id='input', words=words)
        self.tab.refresh()
        view = self.tab.transcript_view
        cursor = view.textCursor()
        cursor.setPosition(self.tab.word_ranges['2'][0]+1)
        pos = view.cursorRect(cursor).center()
        self.assertEqual(view.anchorAt(pos), 'word:2')

        create_menu = view.createStandardContextMenu

        def choose_removal(point):
            menu = create_menu(point)
            menu.exec = lambda pos: menu.actions()[0]
            return menu

        with patch.object(view, "createStandardContextMenu", choose_removal):
            self.app.sendEvent(view.viewport(), QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse, pos, view.viewport().mapToGlobal(pos)))
            event, = self.tab.events
            self.assertEqual((event.text, event.word_ids, event.start, event.end),
                             ('again', ['2'], 2, 2.5))
            self.assertEqual(self.tab.selected_event(), event)
            self.assertEqual(self.tab.table.item(0, 0).checkState(), Qt.CheckState.Checked)
            self.tab.review(False)
            event.action = 'Keep'
            self.app.sendEvent(view.viewport(), QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse, pos, view.viewport().mapToGlobal(pos)))
        saved, = Pipeline(self.pipeline.path).data['filler_events']
        self.assertEqual(saved['id'], event.id)
        self.assertTrue(saved['enabled'])
        self.assertFalse(saved['requires_review'])
        self.assertEqual((saved['action'], saved['review_status']), ('Remove', 'approved'))

    def test_ctrl_click_selects_continuous_audio_and_adds_one_checked_phrase(self):
        self.tab.show()
        self.app.processEvents()
        self.pipeline.active['duration'] = 10
        self.tab.wave.duration = 10
        words = [dict(id=str(i), text=text, start=i*2, end=i*2+.5)
                 for i, text in enumerate(['before', 'again', 'and', 'again', 'after'])]
        self.pipeline.data['transcript'] = dict(source_id='input', words=words)
        phrase = Event('input', 'Filler phrases', 0, 2.5, text='before again', word_ids=['0','1'])
        self.tab.events = [phrase]
        self.tab.refresh()
        view = self.tab.transcript_view

        def point(index):
            cursor = view.textCursor()
            cursor.setPosition(self.tab.word_ranges[str(index)][0]+1)
            return view.cursorRect(cursor).center()

        def click(index, modifier=Qt.KeyboardModifier.NoModifier):
            QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, modifier, point(index))
            selection, = view.extraSelections()
            return selection.cursor.selectedText()

        for first, last in [(1, 3), (3, 1)]:
            self.assertEqual(click(first), 'again')
            self.assertEqual(click(last, Qt.KeyboardModifier.ControlModifier), 'again and again')
            self.assertEqual(self.tab.wave.selection_range, (2, 6.5))
            self.assertIsNone(self.tab.selected_event())
            self.assertEqual(self.tab.events, [phrase])

        create_menu = view.createStandardContextMenu
        def choose_removal(pos):
            menu = create_menu(pos)
            menu.exec = lambda _: menu.actions()[0]
            return menu

        with patch.object(view, 'createStandardContextMenu', choose_removal):
            pos = point(2)
            self.app.sendEvent(view.viewport(), QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse, pos, view.viewport().mapToGlobal(pos)))
        self.assertFalse(phrase.enabled)
        self.assertEqual(len(self.tab.events), 2)
        event = self.tab.selected_event()
        self.assertEqual((event.start, event.end), (2, 6.5))
        self.assertEqual(event.word_ids, ['1','2','3'])
        self.assertEqual(event.text, 'again and again')
        saved = Pipeline(self.pipeline.path).data['filler_events'][-1]
        self.assertTrue(saved['enabled'])
        self.assertEqual((saved['review_status'], saved['action']), ('approved', 'Remove'))
        self.tab.review(False)
        click(1)
        click(3, Qt.KeyboardModifier.ControlModifier)
        with patch.object(view, 'createStandardContextMenu', choose_removal):
            self.tab.transcript_menu(point(3))
        self.assertEqual(len(self.tab.events), 2)
        self.assertEqual(self.tab.selected_event().id, event.id)
        self.assertTrue(event.enabled)
        self.assertEqual(click(4), 'after')
        self.assertEqual(self.tab.wave.selection_range, (8, 8.5))

    def test_word_removal_leaves_phrase_pending(self):
        self.pipeline.active['duration'] = 4
        phrase = Event('input', 'Filler phrases', 1, 2, stage='fillers',
                       text='you know', word_ids=['a', 'b'])
        self.tab.events = [phrase]
        self.tab.add_word_removal(dict(id='b', text='know', start=1.5, end=2))
        self.assertFalse(phrase.enabled)
        self.assertEqual(phrase.review_status, 'pending')
        self.assertEqual(self.tab.selected_event().word_ids, ['b'])

    def test_inspection_before_setup(self):
        python = self.interpreter('.venv')
        self.tab.load(self.source)
        self.assertEqual(self.start.call_args.args[1][:4],
                         [python, '-m', self.tab.worker_module, 'inspect'])

    def test_decline_preserves_review(self):
        self.pipeline.set_events([], 'input', 'fillers')
        self.question.return_value = QMessageBox.StandardButton.No
        self.tab.transcribe_button.click()
        self.question.assert_called_once()
        self.start.assert_not_called()
        self.assertEqual(self.pipeline.data['stages']['fillers']['status'], 'review')

    def test_install_then_transcribe(self):
        self.pipeline.data['transcription_settings'] = dict(
            model='medium', backend='ct2', language='en', timing='forced_aligner')
        self.tab.transcribe_button.click()
        self.assertEqual(self.start.call_args.args[1],
                         ['/bin/bash', str(self.root / self.tab.setup_script), 'medium', 'forced_aligner'])
        self.assertNotIn('fillers', self.pipeline.data['stages'])
        python = self.interpreter(self.tab.runtime)
        self.tab.worker_done(0, None)
        self.assertEqual(self.start.call_args.args[1][:4],
                         [python, '-m', self.tab.worker_module, 'transcribe'])
        self.assertEqual(self.pipeline.data['stages']['fillers']['status'], 'analyzing')

    def test_failed_setup_can_retry_with_partial_environment(self):
        self.interpreter(self.tab.runtime)
        self.tab.transcribe_button.click()
        self.tab.worker_done(1, None)
        self.start.assert_called_once()
        self.assertNotIn('fillers', self.pipeline.data['stages'])
        self.tab.transcribe_button.click()
        self.assertEqual(self.start.call_args.args[1][0], '/bin/bash')

    def test_manual_install_does_not_start_transcription(self):
        self.interpreter(self.tab.runtime)
        self.tab.install_button.click()
        self.assertEqual(self.start.call_args.args[1],
                         ['/bin/bash', str(self.root / self.tab.setup_script), 'small', 'attention'])
        with patch.object(unwanted_gui, 'ring_bell'):
            self.tab.worker_done(0, None)
        self.start.assert_called_once()
        self.assertNotIn('fillers', self.pipeline.data['stages'])

    def test_installed_model_runs_offline(self):
        from auk_local.transcription_worker import cache_root, MANIFEST
        python = self.interpreter(self.tab.runtime)
        model = cache_root() / 'small'
        (model / 'ct2-int8').mkdir(parents=True)
        for name in [*MANIFEST['small']['files'], 'ct2-integrity.json', 'ct2-int8/model.bin']:
            (model / name).touch()
        self.tab.transcribe_button.click()
        self.question.assert_not_called()
        self.assertEqual(self.start.call_args.args[1][:4],
                         [python, '-m', self.tab.worker_module, 'transcribe'])

    def test_cancelled_setup_does_not_transcribe(self):
        self.tab.transcribe_button.click()
        self.tab.cancel()
        self.tab.worker_done(0, None)
        self.start.assert_called_once()
        self.assertTrue(self.tab.transcribe_button.isEnabled())
        self.assertNotIn('fillers', self.pipeline.data['stages'])

    def test_changed_settings_prevent_resume(self):
        self.tab.transcribe_button.click()
        self.pipeline.data['transcription_settings'] = dict(model='turbo', backend='ct2', language='en')
        self.tab.worker_done(0, None)
        self.start.assert_called_once()
        self.assertNotIn('fillers', self.pipeline.data['stages'])
