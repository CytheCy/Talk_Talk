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
            first.export.metadata['artist'].setText('Speaker')
            first.pipeline_controls.mode.setCurrentText('assisted')
            data = json.loads(first.pipeline.path.read_text())
            self.assertEqual(data['noise_settings']['instruction'], 'Preserve my voice.')
            self.assertEqual(data['export_ui']['filename'], 'my output')
            self.assertEqual(data['original']['path'], str(root / 'first' / source.name))
            self.assertNotIn('Files', [w.title() for w in first.tabs.widget(0).findChildren(QGroupBox)])
            self.assertEqual([a.text() for a in first.menu_bar.actions()[0].menu().actions()][:2], ['&Project…', '&Open Project…'])
            first.close()
            reopened = Window(root / 'first' / 'pipeline.json')
            self.addCleanup(reopened.close)
            self.assertEqual(reopened.instruction.toPlainText(), 'Preserve my voice.')
            self.assertFalse(reopened.resume.isChecked())
            self.assertEqual(reopened.export.filename.text(), 'my output')
            self.assertEqual(reopened.export.metadata['artist'].text(), 'Speaker')
            self.assertEqual(reopened.pipeline_controls.mode.currentText(), 'assisted')
            dialog = ProjectDialog(reopened)
            dialog.folder.setText(str(root / 'second'))
            dialog.source.setText(str(source))
            dialog.apply(True)
            second = dialog.window
            self.addCleanup(second.close)
            self.assertEqual(second.pipeline.path.parent, root / 'second')
            self.assertEqual(second.pipeline.data['original']['path'], str(root / 'second' / source.name))
            self.assertEqual(json.loads((root / 'first' / 'pipeline.json').read_text())['noise_settings']['instruction'], 'Preserve my voice.')


if __name__ == '__main__':
    unittest.main()
