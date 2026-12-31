"""Timing after edits, motion, persistence, and movable native video packages."""
import json
from dataclasses import asdict
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch
import wave
import xml.etree.ElementTree as ET

from auk_local.pipeline import Event as EditEvent, Pipeline, fingerprint
from auk_local.stills import source_key
from auk_local.video import (MOVEMENTS, RenderPlan, RenderSettings, build_plan,
                             camera_for, check_current, validate_plan)

try:
    from PySide6.QtGui import QImage, QColor
    from auk_local.kdenlive_export import export_kdenlive, camera_rectangle, KdenliveExportCanceled
    QT = True
except ImportError:
    QT = False


@unittest.skipUnless(QT, 'PySide6 required for image/export tests')
class VideoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pipeline = Pipeline(self.root / 'pipeline.json')
        self.audio = self.root / 'leveled.wav'
        with wave.open(str(self.audio), 'wb') as f:
            f.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
            f.writeframes(b''.join(int(10000 * math.sin(i * math.tau * 440 / 8000)).to_bytes(
                2, 'little', signed=True) for i in range(32000)))
        self.image = self.root / 'still & image.png'
        image = QImage(240, 120, QImage.Format.Format_RGB32)
        for x in range(240):
            for y in range(120):
                image.setPixelColor(x, y, QColor(255, x, y))
        image.save(str(self.image))
        # Sentence 2 was removed. Sentence 3 moves from 7 s to 2.25 s.
        words = [dict(id='a', text='Hello.', start=1., end=2.),
                 dict(id='b', text='Removed.', start=4., end=5.),
                 dict(id='c', text='Last sentence.', start=7., end=8.)]
        self.transcript = dict(source_id='raw-source', words=words)
        self.derived = self.root / 'transcript.json'
        self.derived.write_text(json.dumps(dict(source_id='raw-source', words=[
            dict(words[0], start=.5, end=1.), dict(words[2], start=2.25, end=3.)])))
        source = dict(id='leveled', source_id='edited', output_hash=fingerprint(self.audio),
                      path=str(self.audio), duration=4., transcript_path=str(self.derived), settings={})
        self.pipeline.data.update(transcript=self.transcript, stages={
            'editing': dict(status='complete', output=dict(id='edited')),
            'leveling': dict(status='complete', output=source)},
            stills=dict(images=[dict(source=source_key(self.transcript), sentence_id=i,
                                    path=str(self.image), created='today') for i in (1, 3)]))
        self.settings = RenderSettings(160, 90, 12)
        self.copy_client = Mock()
        self.copy_client.generate.return_value = dict(
            titles=['First title', 'Second title', 'Third title', 'Fourth title', 'Fifth title'],
            about=' '.join(['word'] * 112))

    def plan(self):
        return build_plan(self.pipeline, self.settings)

    def test_timing_uses_retained_word_ids_and_covers_leading_trailing_audio(self):
        plan = self.plan()
        self.assertEqual([s.sentence_id for s in plan.segments], [1, 3])
        self.assertEqual([(s.start_frame, s.end_frame) for s in plan.segments], [(0, 27), (27, 48)])
        self.assertTrue(all(s.camera.kind != 'Static' for s in plan.segments))
        self.pipeline.data['video'] = dict(plan=plan.to_dict())
        self.pipeline.save()
        restored = RenderPlan.from_dict(Pipeline(self.pipeline.path).data['video']['plan'])
        self.assertEqual(restored, plan)
        check_current(self.pipeline, restored)
        self.pipeline.data['stages']['leveling']['status'] = 'stale'
        with self.assertRaisesRegex(ValueError, 'out of date'):
            check_current(self.pipeline, restored)
        with self.assertRaisesRegex(ValueError, 'Voice Leveling'):
            self.plan()

    def test_stills_after_approved_removal_use_retained_timing(self):
        words = self.transcript['words']
        self.pipeline.data['filler_events'] = [asdict(EditEvent('raw-source', 'Filler phrases',
            4, 5, stage='fillers', action='Remove', enabled=True, review_status='approved',
            requires_review=False, word_ids=['b']))]
        key = source_key(dict(self.transcript, words=[words[0], words[2]]))
        self.pipeline.data['stills']['images'] = [
            dict(source=key, sentence_id=i, path=str(self.image)) for i in (1, 2)]
        plan = self.plan()
        self.assertEqual([(s.sentence_id, s.text, s.start_frame) for s in plan.segments],
                         [(1, 'Hello.', 0), (2, 'Last sentence.', 27)])
        check_current(self.pipeline, plan)
        self.pipeline.data['filler_events'].clear()
        with self.assertRaisesRegex(ValueError, 'out of date'):
            check_current(self.pipeline, plan)

    def test_missing_images_changed_media_and_invalid_cuts_rejected(self):
        self.pipeline.data['stills']['images'].pop()
        with self.assertRaisesRegex(ValueError, 'sentence 3'):
            self.plan()
        self.pipeline.data['stills']['images'].append(dict(source=source_key(self.transcript), sentence_id=3, path=str(self.image)))
        plan = self.plan()
        plan.segments[1].start_frame += 1
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            validate_plan(plan)
        plan = self.plan()
        self.audio.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'audio changed'):
            validate_plan(plan)

    def test_combined_still_covers_retained_sentences_and_invalidates_old_timeline(self):
        old = self.plan()
        stills = self.pipeline.data['stills']
        key = source_key(self.transcript)
        stills['groups'] = {key: [[1, 2, 3]]}
        with self.assertRaisesRegex(ValueError, 'out of date'):
            check_current(self.pipeline, old)
        with self.assertRaisesRegex(ValueError, 'sentence 1'):
            self.plan()
        stills['images'].append(dict(source=key, sentence_id=1, sentence_ids=[1, 2, 3], path=str(self.image)))
        plan = self.plan()
        self.assertEqual(len(plan.segments), 1)
        self.assertEqual(plan.segments[0].text, 'Hello. Removed. Last sentence.')
        self.assertEqual((plan.segments[0].start_frame, plan.segments[0].end_frame), (0, 48))
        check_current(self.pipeline, plan)

    def test_all_camera_paths_fill_frame_and_move(self):
        clip = self.plan().segments[0]
        for movement in MOVEMENTS:
            clip.camera = camera_for(movement)
            for size in ((240, 120), (90, 160)):
                first = camera_rectangle(clip, size, 0)
                last = camera_rectangle(clip, size, clip.frames - 1)
                if movement != 'Static hold':
                    self.assertNotEqual(first, last)
                for frame in range(clip.frames):
                    x, y, w, h = camera_rectangle(clip, size, frame)
                    self.assertLessEqual(x, .001)
                    self.assertLessEqual(y, .001)
                    self.assertGreaterEqual(x + w, clip.width - .001)
                    self.assertGreaterEqual(y + h, clip.height - .001)

    def test_default_export_matches_kdenlive_profile_and_narration_duration(self):
        plan = build_plan(self.pipeline, RenderSettings())
        path = export_kdenlive(plan, self.root / 'export', client=self.copy_client)
        tree = ET.parse(path)
        self.assertEqual(tree.findtext(
            "playlist[@id='main_bin']/property[@name='kdenlive:docproperties.profile']"),
            'atsc_1080p_30')
        profile = tree.find('profile')
        self.assertEqual([profile.get(k) for k in ('width', 'height', 'frame_rate_num',
                                                   'frame_rate_den', 'progressive')],
                         ['1920', '1080', '30', '1', '1'])
        entry = tree.find("playlist[@id='audio_track_a']/entry")
        self.assertEqual(int(entry.get('out')) - int(entry.get('in')) + 1, 120)
        self.assertEqual((path.parent / 'media/narration.wav').read_bytes(), self.audio.read_bytes())

    def test_portable_export_editable_effects_nonoverwrite_and_cancel(self):
        plan = self.plan()
        folder = self.root / 'export'
        path = export_kdenlive(plan, folder, client=self.copy_client)
        posting = (folder / 'Title_&_About.txt').read_text(encoding='utf-8')
        self.assertIn('5. Fifth title', posting)
        self.assertEqual(len(posting.split('About\n\n')[1].split()), 112)
        tree = ET.parse(path)
        self.assertTrue(tree.findtext(
            "playlist[@id='main_bin']/property[@name='kdenlive:docproperties.profile']"))
        self.assertEqual(tree.find('profile').get('frame_rate_num'), '12')
        self.assertEqual(len(tree.findall("playlist[@id='video_track_a']/entry")), 2)
        self.assertEqual(len(tree.findall("playlist[@id='audio_track_a']/entry")), 1)
        effects = tree.findall("playlist/entry/filter/property[@name='rect']")
        self.assertEqual(len(effects), 2)
        self.assertIn(';', effects[0].text)
        for prop in tree.findall(".//property[@name='resource']"):
            if prop.text.startswith('media/'):
                self.assertTrue((folder / prop.text).is_file())
                self.assertFalse(Path(prop.text).is_absolute())
        with self.assertRaises(FileExistsError):
            export_kdenlive(plan, folder, client=self.copy_client)
        cancelled = Event()
        cancelled.set()
        with self.assertRaises(KdenliveExportCanceled):
            export_kdenlive(plan, self.root / 'cancelled', cancel=cancelled, client=self.copy_client)
        self.assertFalse((self.root / 'cancelled').exists())
        self.copy_client.generate.assert_called_once()

    def test_failed_or_cancelled_posting_copy_removes_export(self):
        from auk_local.storyboard.provider import GenerationError
        folder = self.root / 'failed'
        self.copy_client.generate.return_value['about'] = ''
        with self.assertRaises(GenerationError):
            export_kdenlive(self.plan(), folder, client=self.copy_client)
        self.assertFalse(folder.exists())
        cancelled = Event()
        self.copy_client.generate.side_effect = lambda *args: cancelled.set()
        with self.assertRaises(KdenliveExportCanceled):
            export_kdenlive(self.plan(), folder, client=self.copy_client, cancel=cancelled)
        self.assertFalse(folder.exists())

    def test_gui_edits_preview_and_reopens_saved_timeline(self):
        from PySide6.QtWidgets import QApplication
        from auk_local.video_gui import VideoTab
        app = QApplication.instance() or QApplication([])
        tab = VideoTab(self.pipeline)
        tab.build_timeline()
        self.assertIsNotNone(tab.plan, tab.status.text())
        tab.change_movement(0, 'Pan left')
        tab.change_start(1, 2.)
        app.processEvents()
        tab.seek(24)
        tab.resize(1000, 850)
        tab.show()
        app.processEvents()
        self.assertEqual(tab.canvas.frame, 24)
        self.assertEqual(tab.plan.segments[0].end_frame, 60)
        snapshot = tab.grab()
        self.assertFalse(snapshot.isNull())
        tab.timer.stop()
        tab.player.stop()
        tab.close()
        restored = VideoTab(Pipeline(self.pipeline.path))
        self.assertEqual(restored.plan.segments[0].movement, 'Pan left')
        self.assertEqual(restored.plan.segments[1].start_frame, 60)
        restored.pipeline.data['stages']['leveling']['status'] = 'stale'
        restored.refresh()
        self.assertIsNone(restored.plan)
        restored.pipeline.data['stages']['leveling']['status'] = 'complete'
        restored.build_timeline()
        self.assertEqual(restored.plan.segments[0].movement, 'Pan left')
        restored.timer.stop()
        restored.player.stop()
        restored.close()

    def test_gui_export_uses_prompt_model_and_retained_narration(self):
        from PySide6.QtWidgets import QApplication
        from auk_local.video_gui import VideoTab
        from auk_local.stills import image_prompt
        app = QApplication.instance() or QApplication([])
        stills = self.pipeline.data['stills']
        stills['settings'] = dict(model='new-model', image_model='image-model')
        shot = dict(prompt='Original illustration prompt')
        stills['images'][0]['prompt'] = image_prompt(shot)
        stills['boards'] = dict(original=dict(provider='compatible', model='original-prompt-model',
                                            endpoint='https://example.com/v1', shots=[shot]))
        tab = VideoTab(self.pipeline)
        tab.build_timeline()
        with patch('auk_local.video_gui.QFileDialog.getExistingDirectory', return_value=str(self.root)), \
                patch('auk_local.video_gui.read_api_key', return_value='test-key'), \
                patch('auk_local.video_gui.VideoExportWorker') as worker:
            tab.export_project()
            kwargs = worker.call_args.kwargs
            self.assertEqual(kwargs['connection'].model, 'original-prompt-model')
            self.assertEqual(kwargs['connection'].provider, 'compatible')
            self.assertEqual(kwargs['connection'].endpoint, 'https://example.com/v1')
            self.assertEqual(kwargs['narration'], 'Hello. Last sentence.')
            worker.return_value.start.assert_called_once()
        tab.timer.stop()
        tab.player.stop()
        tab.close()

    @unittest.skipUnless(shutil.which('melt-7') and shutil.which('ffmpeg'), 'MLT/FFmpeg required')
    def test_mlt_renders_relocated_export_with_motion_and_narration(self):
        plan = self.plan()
        path = export_kdenlive(plan, self.root / 'export', client=self.copy_client)
        relocated = self.root / 'moved package'
        path.parent.rename(relocated)
        self.image.unlink()
        self.audio.unlink()
        output = self.root / 'render.mkv'
        result = subprocess.run(['melt-7', str(relocated / path.name), '-consumer',
            f'avformat:{output}', 'vcodec=ffv1', 'acodec=pcm_s16le', 'real_time=-1', 'threads=1'],
            env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'}, capture_output=True, timeout=40)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace')[-2000:])
        frames = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(output),
            '-map', '0:v:0', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
        stride = 160 * 90 * 3
        self.assertEqual(len(frames), stride * 48)
        self.assertGreater(min(frames[:stride:3]), 240)
        self.assertNotEqual(frames[:stride], frames[24 * stride:25 * stride])
        audio = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(output),
            '-map', '0:a:0', '-ar', '8000', '-ac', '1', '-f', 's16le', '-'])
        self.assertEqual(len(audio), 4 * 8000 * 2)
        # The source tone continues through the last tenth of a second.
        self.assertGreater(len(set(audio[-1600:])), 10)


if __name__ == '__main__':
    unittest.main()
