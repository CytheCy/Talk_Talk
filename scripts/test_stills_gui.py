"""Offscreen Stills workflow, without paid services or credentials."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile
from time import monotonic, sleep
from threading import Event
import unittest
from unittest.mock import patch
from PySide6.QtCore import QItemSelectionModel
from PySide6.QtGui import QImage, QColor
from PySide6.QtWidgets import QApplication, QDialog
from auk_local.pipeline import Pipeline
from auk_local.stills import image_prompt
from auk_local.stills_gui import StillsTab, StillsSettingsDialog
from auk_local.gui import Window

app = QApplication.instance() or QApplication([])


def wait(tab):
    deadline = monotonic() + 5
    while tab.job and monotonic() < deadline:
        app.processEvents()
        sleep(.005)
    assert not tab.job, 'Worker timed out'


def fake_generate(text, output, connection, options, progress, cancel):
    return dict(shots=[dict(sentence_id=i, prompt=f'Image of sentence {i}.') for i in (1, 2)])


class StillsGUI(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {'OPENAI_API_KEY': 'secret-test-key'})
        environment.start()
        self.addCleanup(environment.stop)

    def test_settings_menu_file_picker_save_cancel_and_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            key_file = path / 'credentials' / 'openai.txt'
            key_file.parent.mkdir()
            key_file.write_text('file-test-key\n')
            window = Window(path / 'pipeline.json')
            self.addCleanup(window.close)
            menu = window.menu_bar.actions()[1].menu()
            action = next(a for a in menu.actions() if a.text() == '&Stills…')
            tab = window.stills
            def choose_and_save(dialog):
                self.assertEqual([dialog.provider.itemText(i) for i in range(dialog.provider.count())], ['OpenAI'])
                dialog.model.setText('custom-prompt-model')
                dialog.image_model.setText('custom-image-model')
                with patch('auk_local.stills_gui.QFileDialog.getOpenFileName', return_value=(str(key_file), '')):
                    dialog.browse.click()
                self.assertEqual(dialog.api_key_file.text(), str(key_file))
                dialog.accept()
                return dialog.result()
            with patch.object(StillsSettingsDialog, 'exec', choose_and_save):
                action.trigger()
            settings = Pipeline(window.pipeline.path).data['stills']['settings']
            self.assertEqual(settings['api_key_file'], str(key_file))
            self.assertEqual(settings['model'], 'custom-prompt-model')
            self.assertEqual(settings['image_model'], 'custom-image-model')
            self.assertNotIn('file-test-key', window.pipeline.path.read_text())
            def cancel(dialog):
                dialog.model.setText('discard-this-model')
                dialog.api_key_file.setText('/discard-this-path')
                return QDialog.DialogCode.Rejected
            with patch.object(StillsSettingsDialog, 'exec', cancel):
                action.trigger()
            self.assertEqual(tab.config, settings)
            window.pipeline.data['transcript'] = dict(source_id='audio', words=[dict(text='One. Two.')])
            tab.refresh()
            connections = []
            def prompts(text, output, connection, options, progress, cancel):
                connections.append(connection)
                return fake_generate(text, output, connection, options, progress, cancel)
            with patch('auk_local.stills_gui.generate', prompts):
                tab.start_prompts(); wait(tab)
            self.assertEqual(connections[0].api_key, 'file-test-key')
            self.assertEqual(connections[0].model, 'custom-prompt-model')
            key_file.write_text('rotated-test-key')
            with patch.object(tab, 'start_task') as task:
                tab.start_images('all')
            self.assertEqual(task.call_args.args[0]['connection']['api_key'], 'rotated-test-key')
            self.assertEqual(task.call_args.args[0]['connection']['model'], 'custom-image-model')
            key_file.unlink()
            with patch.object(tab, 'start_task') as task:
                tab.start_prompts()
            task.assert_not_called()
            self.assertIn('Cannot read the API key file', tab.status.text())

    def test_cancel_saves_active_image_and_skips_remaining_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = Pipeline(Path(directory) / 'pipeline.json')
            pipeline.data['transcript'] = dict(source_id='audio', words=[dict(text='One. Two.')])
            tab = StillsTab(pipeline)
            with patch('auk_local.stills_gui.generate', fake_generate):
                tab.start_prompts(); wait(tab)
            entered, release = Event(), Event()
            calls = []
            def image(shot, source, directory, **connection):
                calls.append(shot['sentence_id'])
                entered.set()
                if not release.wait(5):
                    raise RuntimeError('Test gate timed out')
                return dict(source=source, sentence_id=shot['sentence_id'], prompt=image_prompt(shot),
                            path=str(Path(directory) / 'test.png'), created='2026-12-03')
            with patch('auk_local.stills_gui.generate_image', image):
                tab.list.selectAll()
                tab.selected.click()
                self.assertTrue(entered.wait(2))
                tab.cancel_job()
                release.set()
                wait(tab)
            self.assertEqual(calls, [1])
            self.assertEqual(len(Pipeline(pipeline.path).data['stills']['images']), 1)
            self.assertIn('Stopped', tab.status.text())
            tab.close()

    def test_generation_selection_regeneration_reopen_and_source_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = Pipeline(Path(directory) / 'pipeline.json')
            pipeline.data['transcript'] = dict(source_id='audio-one', words=[dict(text='One sentence.'), dict(text='Another sentence!')])
            tab = StillsTab(pipeline)
            with patch('auk_local.stills_gui.generate', fake_generate):
                tab.generate_prompts.click()
                wait(tab)
            self.assertEqual(tab.list.count(), 2)
            self.assertEqual(tab.prompt.toPlainText(), image_prompt(tab.shots[1]))
            tab.list.setCurrentRow(1, QItemSelectionModel.SelectionFlag.ClearAndSelect)
            self.assertEqual(tab.prompt.toPlainText(), image_prompt(tab.shots[2]))
            calls = []
            def image(shot, source, directory, **connection):
                calls.append(shot['sentence_id'])
                path = Path(directory) / f'{len(calls)}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                picture = QImage(8, 8, QImage.Format.Format_RGB32)
                picture.fill(QColor('teal'))
                picture.save(str(path))
                return dict(source=source, sentence_id=shot['sentence_id'], prompt=image_prompt(shot), path=str(path), created='2026-12-03T00:00:00', model='fake')
            with patch('auk_local.stills_gui.generate_image', image):
                tab.selected.click(); wait(tab)
                self.assertEqual(calls, [2])
                tab.all.click(); wait(tab)
                self.assertEqual(calls, [2, 1])
                self.assertEqual(tab.gallery.count(), 2)
                tab.all.click()
                self.assertEqual(calls, [2, 1])
                tab.regenerate.click(); wait(tab)
                self.assertEqual(calls, [2, 1, 2])
                self.assertEqual(tab.gallery.count(), 3)
            self.assertNotIn('secret-test-key', pipeline.path.read_text())
            reopened = StillsTab(Pipeline(pipeline.path))
            self.assertEqual(reopened.gallery.count(), 3)
            self.assertEqual(len(reopened.shots), 2)
            pipeline.data['transcript'] = dict(source_id='audio-two', words=[dict(text='Changed transcript.')])
            tab.refresh()
            self.assertEqual(tab.list.count(), 1)
            self.assertFalse(tab.all.isEnabled())
            self.assertEqual(tab.shots, {})
            self.assertEqual(tab.gallery.count(), 3)
            self.assertIn('earlier transcript', tab.gallery.item(0).text())
            pipeline.data.pop('transcript')
            tab.refresh()
            self.assertFalse(tab.generate_prompts.isEnabled())
            tab.close(); reopened.close()

    def test_tab_order_and_busy_close(self):
        with tempfile.TemporaryDirectory() as directory:
            window = Window(Path(directory) / 'pipeline.json')
            labels = [window.tabs.tabText(i) for i in range(window.tabs.count())]
            self.assertEqual(labels[labels.index('Voice Leveling') + 1], 'Stills')
            window.stills.job = 'images'
            self.assertTrue(window.project_busy())
            self.assertFalse(window.close())
            window.stills.job = None
            window.close()

if __name__ == '__main__': unittest.main()
