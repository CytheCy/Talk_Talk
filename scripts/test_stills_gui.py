"""Offscreen Stills workflow, without paid services or credentials."""
import os
from dataclasses import asdict
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile
from time import monotonic, sleep
from threading import Event
import unittest
from unittest.mock import patch
from PySide6.QtCore import QItemSelectionModel, QSettings
from PySide6.QtGui import QImage, QColor
from PySide6.QtWidgets import QApplication, QDialog
from auk_local.pipeline import Event as EditEvent, Pipeline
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


def fake_generate(text, output, connection, options, progress, cancel, **kwargs):
    return dict(shots=[dict(sentence_id=i, prompt=f'Image of sentence {i}.') for i in (1, 2)])


class StillsGUI(unittest.TestCase):
    def setUp(self):
        settings = QSettings('AuK Local', 'Audio Editor')
        previous_project = settings.value('last_project')
        def restore_project():
            if previous_project is None:
                settings.remove('last_project')
            else:
                settings.setValue('last_project', previous_project)
            settings.sync()
        self.addCleanup(restore_project)
        environment = patch.dict(os.environ, {'OPENAI_API_KEY': 'secret-test-key'})
        environment.start()
        self.addCleanup(environment.stop)

    def test_previous_openai_image_default_upgrades_on_reopen(self):
        for model, endpoint, expected in (
                ('gpt-image-1.5', 'https://api.openai.com/v1', 'gpt-image-2'),
                ('gpt-image-1.5', 'https://api.openai.com/v1/', 'gpt-image-2'),
                ('custom-image-model', 'https://api.openai.com/v1', 'custom-image-model'),
                ('gpt-image-1.5', 'http://localhost:8000/v1', 'gpt-image-1.5')):
            with self.subTest(model=model, endpoint=endpoint), tempfile.TemporaryDirectory() as directory:
                pipeline = Pipeline(Path(directory) / 'pipeline.json')
                pipeline.data['stills'] = dict(boards={}, images=[], settings=dict(
                    image_model=model, image_endpoint=endpoint))
                tab = StillsTab(pipeline)
                self.addCleanup(tab.close)
                self.assertEqual(tab.config['image_model'], expected)
                tab.save_settings()
                self.assertEqual(Pipeline(pipeline.path).data['stills']['settings']['image_model'], expected)

    def test_long_still_wraps_when_window_narrows(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = Pipeline(Path(directory) / 'pipeline.json')
            sentence = 'A sentence with many words ' * 15 + 'ends here.'
            pipeline.data['transcript'] = dict(source_id='audio', words=[dict(text=sentence)])
            tab = StillsTab(pipeline)
            self.addCleanup(tab.close)
            tab.resize(1400, 850)
            tab.show()
            app.processEvents()
            item = tab.list.item(0)
            wide_height = tab.list.visualItemRect(item).height()
            tab.resize(750, 850)
            app.processEvents()
            self.assertGreater(tab.list.visualItemRect(item).height(), wide_height)
            self.assertEqual(tab.list.horizontalScrollBar().maximum(), 0)

    def test_combine_requires_adjacent_rows_and_preserves_groups_on_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = Pipeline(Path(directory) / 'pipeline.json')
            pipeline.data['transcript'] = dict(source_id='audio', words=[dict(text='One. Two. Three. Four.')])
            tab = StillsTab(pipeline)
            self.addCleanup(tab.close)
            tab.accept_prompts(dict(shots=[dict(sentence_id=i, prompt=f'Illustration {i}.') for i in range(1, 5)]))
            original_key = tab.board_key
            tab.list.item(2).setSelected(True)
            self.assertFalse(tab.combine.isEnabled())
            tab.combine_selected()
            self.assertEqual(tab.list.count(), 4)
            tab.list.item(1).setSelected(True)
            self.assertTrue(tab.combine.isEnabled())
            tab.job = 'images'
            tab.update_buttons()
            self.assertFalse(tab.combine.isEnabled())
            tab.combine_selected()
            self.assertEqual(tab.list.count(), 4)
            tab.job = None
            tab.update_buttons()
            tab.combine.click()
            self.assertEqual(tab.list.count(), 2)
            self.assertEqual([s.id for s in tab.sentences], [1, 4])
            self.assertEqual(tab.sentences[0].text, 'One. Two. Three.')
            self.assertEqual(tab.shots[1]['sentence_ids'], [1, 2, 3])
            self.assertIn('Illustration 2.', tab.prompt.toPlainText())
            self.assertEqual(set(tab.shots), {1, 4})
            self.assertNotEqual(tab.board_key, original_key)
            tab.list.setCurrentRow(1, QItemSelectionModel.SelectionFlag.ClearAndSelect)
            self.assertEqual(tab.prompt.toPlainText(), image_prompt(tab.shots[4]))
            with patch.object(tab, 'start_task') as task:
                tab.start_images('selected')
            self.assertEqual([s['sentence_id'] for s in task.call_args.args[0]['shots']], [4])
            with patch.object(tab, 'start_task') as task:
                tab.start_prompts()
            self.assertEqual([s.id for s in task.call_args.args[0]['sentences']], [1, 4])
            reopened = StillsTab(Pipeline(pipeline.path))
            self.addCleanup(reopened.close)
            self.assertEqual(reopened.list.count(), 2)
            self.assertEqual(reopened.shots, tab.shots)
            reopened.list.selectAll()
            reopened.combine.click()
            self.assertEqual(reopened.list.count(), 1)
            self.assertEqual(reopened.shots[1]['sentence_ids'], [1, 2, 3, 4])
            pipeline.data['transcript']['source_id'] = 'other'
            tab.refresh()
            self.assertEqual(tab.list.count(), 4)
            self.assertFalse(tab.shots)

    def test_removals_apply_to_rows_and_both_prompt_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = Pipeline(Path(directory) / 'pipeline.json')
            words = [dict(id=str(i), text=t) for i, t in enumerate(
                ['You', 'know', 'this.', 'Um.', 'You', 'know', 'that.'])]
            pipeline.data['transcript'] = dict(source_id='audio', words=words)
            tab = StillsTab(pipeline)
            self.addCleanup(tab.close)
            tab.accept_prompts(dict(shots=[dict(sentence_id=1, prompt='Old prompt')]))
            old_key = tab.board_key
            removal = asdict(EditEvent('audio', 'Filler phrases', 0, 1, stage='fillers',
                action='Remove', enabled=True, review_status='approved', requires_review=False,
                word_ids=['0', '1', '3']))
            pipeline.data['filler_events'] = [removal]
            tab.refresh()
            self.assertNotEqual(old_key, tab.board_key)
            self.assertFalse(tab.shots)
            self.assertEqual([tab.list.item(i).toolTip() for i in range(tab.list.count())],
                             ['this.', 'You know that.'])
            with patch.object(tab, 'start_task') as task:
                tab.start_prompts()
                tab.start_images('selected')
                full, selected = [call.args[0] for call in task.call_args_list]
            for request in (full, selected):
                self.assertEqual(request['text'], 'this. You know that.')
            self.assertEqual([s.text for s in full['sentences']], ['this.', 'You know that.'])
            self.assertEqual([s.text for s in selected['sentences']], ['this.'])
            self.assertEqual(len(pipeline.data['transcript']['words']), 7)
            for change in (dict(enabled=False), dict(review_status='pending'), dict(requires_review=True),
                           dict(action='Keep'), dict(action='Silence'), dict(source_id='other')):
                pipeline.data['filler_events'] = [dict(removal, **change)]
                tab.refresh()
                self.assertEqual(tab.board_key, old_key)
            pipeline.data['filler_events'] = [removal]
            pipeline.data['editing_excluded'] = [removal['id']]
            tab.refresh()
            self.assertEqual(tab.board_key, old_key)
            pipeline.data['editing_excluded'] = []
            removal['word_ids'] = [w['id'] for w in words]
            tab.refresh()
            self.assertEqual(tab.list.count(), 0)
            self.assertFalse(tab.generate_prompts.isEnabled())

    def test_combine_before_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = Pipeline(Path(directory) / 'pipeline.json')
            pipeline.data['transcript'] = dict(source_id='audio', words=[dict(text='One. Two.')])
            tab = StillsTab(pipeline)
            self.addCleanup(tab.close)
            tab.list.selectAll()
            tab.combine.click()
            self.assertEqual(tab.list.count(), 1)
            self.assertEqual(tab.sentences[0].text, 'One. Two.')
            self.assertTrue(tab.generate_prompts.isEnabled())
            self.assertFalse(tab.all.isEnabled())
            tab.accept_prompts(dict(shots=[dict(sentence_id=1, prompt='Combined illustration.')]))
            self.assertEqual(tab.shots[1]['sentence_ids'], [1, 2])
            self.assertTrue(tab.all.isEnabled())

    def test_selected_creates_missing_combined_prompt_and_preserves_existing_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = Pipeline(Path(directory) / 'pipeline.json')
            pipeline.data['transcript'] = dict(source_id='audio', words=[dict(text='One. Two. Three.')])
            tab = StillsTab(pipeline)
            self.addCleanup(tab.close)
            tab.list.item(1).setSelected(True)
            tab.combine.click()
            tab.accept_prompts(dict(shots=[dict(sentence_id=3, prompt='Existing illustration.')]))
            self.assertTrue(tab.selected.isEnabled())
            calls = []
            def prompts(text, output, connection, options, progress, cancel, **kwargs):
                self.assertEqual(text, 'One. Two. Three.')
                self.assertEqual([(s.id, s.text) for s in kwargs['sentences']], [(1, 'One. Two.')])
                return dict(shots=[dict(sentence_id=1, prompt='Combined illustration.')])
            def image(shot, source, directory, **connection):
                calls.append(shot)
                return dict(source=source, sentence_id=shot['sentence_id'], sentence_ids=shot['sentence_ids'],
                            prompt=image_prompt(shot), path=str(Path(directory) / 'test.png'), created='2026-12-04')
            with patch('auk_local.stills_gui.generate', prompts), patch('auk_local.stills_gui.generate_image', image):
                tab.selected.click()
                wait(tab)
            self.assertIsNone(tab.error)
            self.assertEqual([s['sentence_id'] for s in calls], [1])
            self.assertEqual(calls[0]['sentence_ids'], [1, 2])
            reopened = StillsTab(Pipeline(pipeline.path))
            self.addCleanup(reopened.close)
            self.assertEqual(set(reopened.shots), {1, 3})
            self.assertEqual(reopened.shots[3]['prompt'], 'Existing illustration.')
            self.assertEqual(len(reopened.state['images']), 1)

    def test_selected_without_credentials_explains_settings(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'OPENAI_API_KEY': ''}):
            pipeline = Pipeline(Path(directory) / 'pipeline.json')
            pipeline.data['transcript'] = dict(source_id='audio', words=[dict(text='One.')])
            tab = StillsTab(pipeline)
            self.addCleanup(tab.close)
            self.assertTrue(tab.selected.isEnabled())
            with patch.object(tab, 'start_task') as task:
                tab.selected.click()
            task.assert_not_called()
            self.assertIn('Settings → Stills', tab.status.text())

    def test_missing_generates_across_transcript_and_preserves_completed_images(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = Pipeline(Path(directory) / 'pipeline.json')
            tab = StillsTab(pipeline)
            self.addCleanup(tab.close)
            self.assertFalse(tab.missing.isEnabled())
            pipeline.data['transcript'] = dict(source_id='audio', words=[dict(text='One. Two. Three. Four.')])
            tab.refresh()
            self.assertTrue(tab.missing.isEnabled())
            tab.list.setCurrentRow(2, QItemSelectionModel.SelectionFlag.ClearAndSelect)
            tab.list.item(3).setSelected(True)
            tab.combine.click()
            tab.accept_prompts(dict(shots=[dict(sentence_id=i, prompt=f'Existing illustration {i}.') for i in (1, 2)]))

            def saved_image(shot, source, directory, **connection):
                path = Path(directory) / f"{shot['sentence_id']}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                picture = QImage(8, 8, QImage.Format.Format_RGB32)
                picture.fill(QColor('teal'))
                picture.save(str(path))
                return dict(source=source, sentence_id=shot['sentence_id'],
                            sentence_ids=shot['sentence_ids'], prompt=image_prompt(shot),
                            path=str(path), created='2026-12-05')

            images_dir = Path(directory) / 'stills' / 'images'
            completed = saved_image(tab.shots[1], tab.current_source, images_dir)
            tab.accept_image(completed)
            deleted = saved_image(tab.shots[2], tab.current_source, images_dir)
            tab.accept_image(deleted)
            Path(deleted['path']).unlink()
            original = Path(completed['path']).read_bytes()
            tab.list.clearSelection()

            def prompts(text, output, connection, options, progress, cancel, **kwargs):
                self.assertEqual([(s.id, s.text) for s in kwargs['sentences']], [(3, 'Three. Four.')])
                return dict(shots=[dict(sentence_id=3, prompt='Combined illustration.')])

            with patch('auk_local.stills_gui.generate', side_effect=prompts) as generate, \
                    patch('auk_local.stills_gui.generate_image', side_effect=saved_image) as images:
                tab.missing.click()
                self.assertFalse(tab.missing.isEnabled())
                wait(tab)
            self.assertIsNone(tab.error)
            generate.assert_called_once()
            self.assertEqual([call.args[0]['sentence_id'] for call in images.call_args_list], [2, 3])
            self.assertEqual(images.call_args_list[1].args[0]['sentence_ids'], [3, 4])
            self.assertEqual(Path(completed['path']).read_bytes(), original)
            self.assertEqual(tab.shots[1]['prompt'], 'Existing illustration 1.')
            self.assertFalse(tab.missing.isEnabled())
            reopened = StillsTab(Pipeline(pipeline.path))
            self.addCleanup(reopened.close)
            self.assertEqual(len(reopened.state['images']), 4)
            self.assertFalse(reopened.missing.isEnabled())
            with patch.object(reopened, 'start_task') as task:
                reopened.start_images('missing')
            task.assert_not_called()
            self.assertIn('No pending stills in the transcript', reopened.status.text())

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
            def prompts(text, output, connection, options, progress, cancel, **kwargs):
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
