"""Offscreen checks for project import, reopen and automatic settings saves."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import wave
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication, QGroupBox
from auk_local.gui import Window, ProjectDialog
from auk_local.project import create_project

app = QApplication.instance() or QApplication([])


class ProjectGUI(unittest.TestCase):
    def test_import_save_reopen_and_switch(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'XDG_STATE_HOME': directory, 'XDG_CONFIG_HOME': directory}):
            root = Path(directory)
            source = root / 'speech.wav'
            with wave.open(str(source), 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                audio.writeframes(b'\0\0' * 1600)
            first = Window(create_project(root / 'first'))
            self.addCleanup(first.close)
            first.import_project_audio(source)
            first.instruction.setPlainText('Preserve my voice.')
            first.resume.setChecked(False)
            first.export.filename.setText('my output')
            first.pipeline_controls.mode.setCurrentText('assisted')
            data = json.loads(first.pipeline.path.read_text())
            self.assertEqual(data['noise_settings']['instruction'], 'Preserve my voice.')
            self.assertEqual(data['export_ui']['filename'], 'my output')
            self.assertEqual(data['original']['path'], str(root / 'first' / source.name))
            self.assertNotIn('Files', [w.title() for w in first.tabs.widget(0).findChildren(QGroupBox)])
            self.assertEqual([a.text() for a in first.menu_bar.actions()[0].menu().actions()][:2], ['&New Project…', '&Open Project…'])
            self.assertIn(str(root / 'first' / source.name), first.input_metadata.text())
            self.assertNotIn('Choose File', first.input_metadata.text())
            self.assertTrue(first.start.isEnabled())
            source.unlink()  # Startup must use the project's copy.
            first.close()
            reopened = Window()
            self.addCleanup(reopened.close)
            self.assertEqual(reopened.instruction.toPlainText(), 'Preserve my voice.')
            self.assertFalse(reopened.resume.isChecked())
            self.assertEqual(reopened.export.filename.text(), 'my output')
            self.assertEqual(reopened.pipeline_controls.mode.currentText(), 'assisted')
            dialog = ProjectDialog(reopened)
            self.assertEqual(dialog.folder.text(), '')
            self.assertEqual(dialog.source.text(), '')
            self.assertFalse(dialog.source_row.isEnabled())
            dialog.folder.setText(str(root / 'second'))
            self.assertTrue(dialog.source_row.isEnabled())
            dialog.source.setText(reopened.source.text())
            dialog.apply(True)
            second = dialog.window
            self.addCleanup(second.close)
            self.assertEqual(second.pipeline.path.parent, root / 'second')
            self.assertEqual(second.pipeline.data['original']['path'], str(root / 'second' / source.name))
            self.assertEqual(json.loads((root / 'first' / 'pipeline.json').read_text())['noise_settings']['instruction'], 'Preserve my voice.')
            second.close()
            restored = Window()
            self.addCleanup(restored.close)
            self.assertEqual(restored.pipeline.path, root / 'second' / 'pipeline.json')
            self.assertEqual(restored.source.text(), str(root / 'second' / source.name))
            self.assertIn(restored.source.text(), restored.input_metadata.text())
            self.assertEqual(restored.menu_bar.title.text(), 'Talk Talk · second')
            self.assertEqual(restored.menu_bar.title.toolTip(), f'Folder: {root / "second"}')

    def test_startup_never_restores_legacy_audio_and_reports_missing_project(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'XDG_STATE_HOME': directory, 'XDG_CONFIG_HOME': directory}):
            from PySide6.QtCore import QSettings
            from auk_local.pipeline import Pipeline
            root = Path(directory)
            legacy = Pipeline(root / 'auk-local' / 'pipeline.json')
            legacy.data['original'] = dict(path='/old/source.wav', duration=1, sample_rate=16000, channels=1)
            legacy.save()
            settings = QSettings('AuK Local', 'Audio Editor')
            settings.setValue('last_project', str(root / 'missing' / 'pipeline.json'))
            window = Window()
            self.addCleanup(window.close)
            self.assertFalse(window.is_project)
            self.assertEqual(window.source.text(), '')
            self.assertFalse(window.start.isEnabled())
            self.assertIn('Could not reopen', window.status.text())
            self.assertNotIn('/old/source.wav', window.input_metadata.text())

    def test_missing_source_and_corrupt_project_startup(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'XDG_STATE_HOME': directory, 'XDG_CONFIG_HOME': directory}):
            from auk_local.pipeline import Pipeline
            root = Path(directory)
            path = create_project(root / 'project')
            pipeline = Pipeline(path)
            pipeline.original(dict(path=str(root / 'project' / 'gone.wav'), duration=1, sample_rate=16000, channels=1))
            window = Window(path)
            self.assertIn('Missing file', window.input_metadata.text())
            self.assertFalse(window.start.isEnabled())
            window.close()
            path.write_text('broken JSON')
            fallback = Window()
            self.addCleanup(fallback.close)
            self.assertFalse(fallback.is_project)
            self.assertFalse(fallback.tabs.isEnabled())
            self.assertIn('Could not reopen', fallback.status.text())
            self.assertEqual(fallback.settings.value('last_project'), str(path))

    def test_empty_project_then_import_and_failed_new_import(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'XDG_STATE_HOME': directory, 'XDG_CONFIG_HOME': directory}):
            root = Path(directory)
            window = Window(create_project(root / 'empty'))
            self.addCleanup(window.close)
            self.assertFalse(window.start.isEnabled())
            self.assertIn('No source audio', window.input_metadata.text())
            source = root / 'speech.wav'
            with wave.open(str(source), 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                audio.writeframes(b'\0\0' * 1600)
            window.import_project_audio(source)
            self.assertTrue(window.start.isEnabled())
            self.assertIn(str(root / 'empty' / source.name), window.input_metadata.text())
            invalid = root / 'invalid.wav'
            invalid.write_text('invalid audio')
            dialog = ProjectDialog(window)
            dialog.folder.setText(str(root / 'failed'))
            dialog.source.setText(str(invalid))
            with patch('auk_local.gui.QMessageBox.warning') as warning:
                dialog.apply(True)
                warning.assert_called_once()
            self.assertIs(dialog.window, window)
            self.assertFalse((root / 'failed' / 'pipeline.json').exists())
            self.assertEqual(window.settings.value('last_project'), str(window.pipeline.path))


if __name__ == '__main__':
    unittest.main()
