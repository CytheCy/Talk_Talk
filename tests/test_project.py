import tempfile
import unittest
import wave
from pathlib import Path

from auk_local.pipeline import Pipeline
from auk_local.project import create_project, import_source


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'recording.wav'
        with wave.open(str(self.source), 'wb') as audio:
            audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            audio.writeframes(b'\0\0' * 1600)
        self.pipeline = Pipeline(create_project(self.root / 'project'))

    def test_import_owns_copy_and_roundtrips_state(self):
        audio = import_source(self.pipeline, self.source)
        self.pipeline.original(audio)
        self.source.unlink()
        reopened = Pipeline(self.pipeline.path)
        self.assertEqual(reopened.data['original'], audio)
        self.assertTrue(Path(audio['path']).is_file())
        self.assertEqual(Path(audio['path']).parent, self.pipeline.path.parent)
        self.assertEqual(create_project(self.pipeline.path.parent), self.pipeline.path)
        self.assertEqual(Pipeline(self.pipeline.path).data['original'], audio)

    def test_collision_does_not_overwrite_existing_audio(self):
        existing = self.pipeline.path.parent / self.source.name
        existing.write_bytes(b'keep this')
        audio = import_source(self.pipeline, self.source)
        self.assertEqual(existing.read_bytes(), b'keep this')
        self.assertEqual(Path(audio['path']).read_bytes(), self.source.read_bytes())
        self.assertNotEqual(Path(audio['path']), existing)

    def test_invalid_audio_does_not_change_project(self):
        self.source.write_text('invalid audio')
        with self.assertRaises(Exception):
            import_source(self.pipeline, self.source)
        self.assertIsNone(Pipeline(self.pipeline.path).data['original'])
        self.assertFalse((self.pipeline.path.parent / self.source.name).exists())
