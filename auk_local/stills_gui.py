"""Sentence prompt review and asynchronous still generation."""
import json
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, QThread, Signal, QSize, QUrl, QItemSelectionModel
from PySide6.QtGui import QIcon, QPixmap, QDesktopServices
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QDialog, QDialogButtonBox, QFileDialog, QMessageBox,
    QLabel, QLineEdit, QComboBox, QPlainTextEdit, QPushButton, QListWidget,
    QListWidgetItem, QAbstractItemView, QProgressBar, QSplitter, QScrollArea, QFrame)

from auk_local.notifications import ring_bell
from .stills import (stills_transcript, transcript_text, source_key, prompt_key, image_prompt,
                     image_exists, generate_image, read_api_key, still_sentences, DEFAULT_IMAGE_MODEL)
from .storyboard.direction import DEFAULT_STYLE
from .storyboard.provider import Connection
from .storyboard.storyboard import generate, Options


class StillsWorker(QThread):
    progress = Signal(str, int, int)
    prompts = Signal(dict)
    image = Signal(dict)
    failed = Signal(str)

    def __init__(self, task, parent):
        super().__init__(parent)
        self.task = task
        self.cancelled = Event()

    def run(self):
        task = self.task
        try:
            if task['command'] == 'prompts' or task.get('sentences'):
                output = task['output']
                def progress(message, done, total):
                    checkpoint = output.with_suffix('.checkpoint.json')
                    if checkpoint.exists():
                        self.prompts.emit(json.loads(checkpoint.read_text()))
                    self.progress.emit(message, done, total)
                state = generate(task['text'], output, task.get('prompt_connection', task['connection']),
                                 Options(style=task['style']), progress, self.cancelled,
                                 sentences=task['sentences'])
                self.prompts.emit(state)
            if task['command'] == 'images':
                shots = {s['sentence_id']: s for s in task['shots']}
                if task.get('sentences'):
                    groups = task['groups']
                    shots.update({s['sentence_id']: dict(s, sentence_ids=groups.get(s['sentence_id'], [s['sentence_id']]))
                                  for s in state['shots']})
                shots = [shots[i] for i in sorted(shots)]
                total = len(shots)
                for index, shot in enumerate(shots):
                    if self.cancelled.is_set():
                        break
                    self.progress.emit(f"Generating still {shot['sentence_id']}…", index, total)
                    image = generate_image(shot, task['source'], task['directory'], **task['connection'])
                    self.image.emit(image)
                    self.progress.emit('Still saved.', index + 1, total)
        except Exception as exc:
            self.failed.emit(str(exc))


DEFAULT_SETTINGS = dict(provider='openai', model='gpt-5.1',
    endpoint='https://api.openai.com/v1', style=DEFAULT_STYLE,
    image_model=DEFAULT_IMAGE_MODEL, image_endpoint='https://api.openai.com/v1',
    api_key_file='', size='1536x1024', quality='medium')


class StillsSettingsDialog(QDialog):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Stills Settings')
        self.resize(640, 470)
        self.original = settings
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.provider = QComboBox()
        self.provider.addItem('OpenAI', 'openai')
        self.model = QLineEdit(settings['model'])
        self.image_model = QLineEdit(settings['image_model'])
        self.api_key_file = QLineEdit(settings['api_key_file'])
        self.api_key_file.setPlaceholderText('Full path to a text file containing your API key')
        file_row = QHBoxLayout()
        file_row.addWidget(self.api_key_file)
        self.browse = QPushButton('Browse…')
        self.browse.clicked.connect(self.choose_key_file)
        file_row.addWidget(self.browse)
        self.style = QPlainTextEdit(settings['style'])
        self.style.setMaximumHeight(100)
        self.size = QComboBox()
        self.size.addItems(['1536x1024', '1024x1024', '1024x1536', 'auto'])
        self.size.setCurrentText(settings['size'])
        self.quality = QComboBox()
        self.quality.addItems(['low', 'medium', 'high', 'auto'])
        self.quality.setCurrentText(settings['quality'])
        form.addRow('AI provider', self.provider)
        form.addRow('Prompt model', self.model)
        form.addRow('Image model', self.image_model)
        form.addRow('API key file', file_row)
        form.addRow('Art direction', self.style)
        form.addRow('Image size', self.size)
        form.addRow('Image quality', self.quality)
        layout.addLayout(form)
        note = QLabel('Choose the folder and file containing your OpenAI API key. '
                      'The file must contain only the key. Only its location is saved. '
                      'Leave blank to use OPENAI_API_KEY.')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def choose_key_file(self):
        current = self.api_key_file.text().strip()
        initial = str(Path(current).expanduser()) if current else str(Path.home())
        name, _ = QFileDialog.getOpenFileName(self, 'Choose OpenAI API key file', initial,
                                             'All files (*);;Text files (*.txt)')
        if name:
            self.api_key_file.setText(name)

    def values(self):
        return dict(self.original, provider=self.provider.currentData(), model=self.model.text().strip(),
                    image_model=self.image_model.text().strip(), api_key_file=self.api_key_file.text().strip(),
                    style=self.style.toPlainText(), size=self.size.currentText(), quality=self.quality.currentText())

    def accept(self):
        values = self.values()
        if not values['model'] or not values['image_model'] or not values['style'].strip():
            QMessageBox.warning(self, 'Stills Settings', 'Enter both models and an art direction.')
            return
        if values['api_key_file']:
            try:
                read_api_key(values['api_key_file'])
            except ValueError as exc:
                QMessageBox.warning(self, 'Stills Settings', str(exc))
                return
        super().accept()


class StillsTab(QWidget):
    def __init__(self, pipeline):
        super().__init__()
        self.pipeline = pipeline
        self.job = None
        self.worker = None
        self.current_source = None
        self.sentences = []
        self.shots = {}
        self.state = pipeline.data.setdefault('stills', {'boards': {}, 'images': []})
        self.config = dict(DEFAULT_SETTINGS, **self.state.get('settings', {}))
        if (self.config['image_model'] == 'gpt-image-1.5'
                and self.config['image_endpoint'].rstrip('/') == DEFAULT_SETTINGS['image_endpoint']):
            self.config['image_model'] = DEFAULT_IMAGE_MODEL
        if self.config['provider'] != 'openai':
            self.config.update(provider='openai', model=DEFAULT_SETTINGS['model'],
                               endpoint=DEFAULT_SETTINGS['endpoint'])
        layout = QVBoxLayout(self)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        note = QLabel('Configure the AI provider, models and API key file in Settings → Stills. '
                      'API usage may be billed.')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.generate_prompts = QPushButton('Generate Prompts')
        self.generate_prompts.clicked.connect(self.start_prompts)
        layout.addWidget(self.generate_prompts)
        row = QHBoxLayout()
        row.addWidget(QLabel('Stills'))
        row.addStretch()
        self.selected = QPushButton('Generate Selected')
        self.missing = QPushButton('Generate Missing')
        self.all = QPushButton('Generate All')
        self.regenerate = QPushButton('Regenerate')
        self.combine = QPushButton('Combine')
        self.combine.clicked.connect(self.combine_selected)
        self.combine.setToolTip('Combine two or more consecutive selected stills into one still.')
        self.selected.clicked.connect(lambda: self.start_images('selected'))
        self.missing.clicked.connect(lambda: self.start_images('missing'))
        self.all.clicked.connect(lambda: self.start_images('all'))
        self.regenerate.clicked.connect(lambda: self.start_images('regenerate'))
        self.selected.setToolTip('Generate selected pending stills, creating any missing prompts first.')
        self.missing.setToolTip('Generate all missing stills, creating any missing prompts first; keep completed images.')
        self.all.setToolTip('Generate every pending still; keep completed images.')
        self.regenerate.setToolTip('Generate a new version of each selected still; keep earlier versions.')
        for widget in (self.combine, self.selected, self.missing, self.all, self.regenerate):
            row.addWidget(widget)
        layout.addLayout(row)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setMinimumHeight(155)
        self.list.currentRowChanged.connect(self.show_prompt)
        self.list.itemSelectionChanged.connect(self.update_buttons)
        self.stills_splitter = QSplitter(Qt.Orientation.Vertical)
        self.stills_splitter.setChildrenCollapsible(False)
        self.stills_splitter.setHandleWidth(8)
        self.stills_splitter.addWidget(self.list)
        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.addWidget(QLabel('Selected prompt'))
        self.prompt = QPlainTextEdit()
        self.prompt.setReadOnly(True)
        self.prompt.setMinimumHeight(140)
        details_layout.addWidget(self.prompt)
        details_layout.addWidget(QLabel('Generated stills · double-click to open · earlier versions are retained'))
        self.gallery = QListWidget()
        self.gallery.setViewMode(QListWidget.ViewMode.IconMode)
        self.gallery.setIconSize(QSize(224, 150))
        self.gallery.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.gallery.setMinimumHeight(205)
        self.gallery.itemDoubleClicked.connect(self.open_image)
        details_layout.addWidget(self.gallery)
        # Keep the prompt and gallery usable without limiting the list's height.
        details_scroll = QScrollArea()
        details_scroll.setWidgetResizable(True)
        details_scroll.setFrameShape(QFrame.Shape.NoFrame)
        details_scroll.setMinimumHeight(80)
        details_scroll.setWidget(details)
        self.stills_splitter.addWidget(details_scroll)
        self.stills_splitter.setStretchFactor(0, 1)
        self.stills_splitter.setStretchFactor(1, 2)
        self.stills_splitter.setSizes([200, 400])
        self.stills_splitter.handle(1).setToolTip('Drag up or down to resize the Stills list.')
        layout.addWidget(self.stills_splitter, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.bar = QProgressBar()
        layout.addWidget(self.bar)
        self.cancel = QPushButton('Cancel')
        self.cancel.clicked.connect(self.cancel_job)
        layout.addWidget(self.cancel)
        self.refresh()

    def prompt_settings(self):
        return {key: self.config[key] for key in ('provider', 'model', 'endpoint', 'style')}

    def save_settings(self):
        self.state['settings'] = dict(self.config)
        self.pipeline.save()
        self.refresh()

    def show_settings(self):
        if self.job:
            self.status.setText('Wait for generation to finish before changing Stills settings.')
            return
        dialog = StillsSettingsDialog(self.config, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.config = dialog.values()
            self.save_settings()
        dialog.deleteLater()

    def refresh(self, *_):
        if self.job:
            return
        transcript = stills_transcript(self.pipeline.data)
        self.narration = transcript_text(transcript)
        self.current_source = source_key(transcript)
        self.sentences = still_sentences(transcript, self.state)
        settings = self.prompt_settings()
        self.groups = self.state.get('groups', {}).get(self.current_source, [])
        if self.groups:
            settings = dict(settings, groups=self.groups)
        self.board_key = prompt_key(self.current_source, settings)
        board = self.state['boards'].get(self.board_key, {})
        self.shots = {s['sentence_id']: s for s in board.get('shots', [])}
        if self.sentences:
            self.info.setText(f'{len(self.sentences)} stills · Ctrl/Shift-click consecutive rows, then Combine.')
        elif transcript:
            self.info.setText('No sentences remain. Review the removal decisions in Filler Words.')
        else:
            self.info.setText('No transcript. Generate a transcript in Filler Words first.')
        self.render_list()
        self.render_gallery()

    def render_list(self):
        current = self.list.currentRow()
        selected = {self.list.row(item) for item in self.list.selectedItems()}
        self.list.blockSignals(True)
        self.list.clear()
        for sentence in self.sentences:
            shot = self.shots.get(sentence.id)
            status = 'Prompt pending' if not shot else ('Generated' if image_exists(self.state['images'], self.current_source, shot) else 'Ready')
            group = next((g for g in self.groups if g[0] == sentence.id), [sentence.id])
            label = f'{group[0]:03d}–{group[-1]:03d}' if len(group) > 1 else f'{sentence.id:03d}'
            item = QListWidgetItem(f'{label} · {status} · {sentence.text}')
            item.setToolTip(sentence.text)
            self.list.addItem(item)
        if self.sentences:
            self.list.setCurrentRow(max(0, min(current, len(self.sentences) - 1)),
                                   QItemSelectionModel.SelectionFlag.NoUpdate)
            if current < 0:
                selected = {0}
            for index in selected:
                if index < self.list.count():
                    self.list.item(index).setSelected(True)
        self.list.blockSignals(False)
        self.show_prompt(self.list.currentRow())
        self.update_buttons()

    def show_prompt(self, row):
        shot = self.shots.get(self.sentences[row].id) if 0 <= row < len(self.sentences) else None
        self.prompt.setPlainText(image_prompt(shot) if shot else 'Generate prompts to see the illustration prompt for this sentence.')

    def render_gallery(self):
        self.gallery.clear()
        for image in self.state['images']:
            pixmap = QPixmap(image['path'])
            ids = image.get('sentence_ids', [image['sentence_id']])
            number = f'{ids[0]:03d}–{ids[-1]:03d}' if len(ids) > 1 else f'{ids[0]:03d}'
            label = f"Still {number} · {image['created'][:19]}"
            if image['source'] != self.current_source:
                label += ' · earlier transcript'
            if pixmap.isNull():
                label += ' · file missing'
            icon = QIcon(pixmap.scaled(224, 150, Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation))
            item = QListWidgetItem(icon, label)
            item.setData(Qt.ItemDataRole.UserRole, image['path'])
            item.setToolTip(image['prompt'])
            self.gallery.addItem(item)

    def open_image(self, item):
        QDesktopServices.openUrl(QUrl.fromLocalFile(item.data(Qt.ItemDataRole.UserRole)))

    def update_buttons(self):
        idle = not self.job
        self.generate_prompts.setEnabled(idle and bool(self.sentences))
        rows = sorted(self.list.row(item) for item in self.list.selectedItems())
        ids = [self.sentences[row].id for row in rows]
        consecutive = len(rows) >= 2 and rows == list(range(rows[0], rows[-1] + 1))
        self.combine.setEnabled(idle and consecutive)
        self.selected.setEnabled(idle and bool(ids))
        self.missing.setEnabled(idle and any(
            s.id not in self.shots or not image_exists(self.state['images'], self.current_source, self.shots[s.id])
            for s in self.sentences))
        self.regenerate.setEnabled(idle and any(i in self.shots for i in ids))
        self.all.setEnabled(idle and bool(self.shots) and len(self.shots) == len(self.sentences))
        self.cancel.setEnabled(not idle)

    def combine_selected(self):
        if self.job:
            return
        rows = sorted(self.list.row(item) for item in self.list.selectedItems())
        if len(rows) < 2 or rows != list(range(rows[0], rows[-1] + 1)):
            self.status.setText('Select two or more consecutive stills to combine.')
            return
        old_groups = {group[0]: group for group in self.groups}
        groups = [old_groups.get(s.id, [s.id]) for s in self.sentences]
        merged = [i for group in groups[rows[0]:rows[-1] + 1] for i in group]
        groups[rows[0]:rows[-1] + 1] = [merged]
        shots = dict(self.shots)
        members = [shots.pop(self.sentences[row].id, None) for row in rows]
        if all(members):
            shots[merged[0]] = dict(sentence_id=merged[0], sentence_ids=merged,
                prompt='Create one unified illustration for the following consecutive passages. '
                       'Use a single coherent composition.\n\n' +
                       '\n\n'.join(shot['prompt'] for shot in members))
        self.state.setdefault('groups', {})[self.current_source] = [g for g in groups if len(g) > 1]
        self.refresh()
        self.state['boards'][self.board_key] = dict(shots=list(shots.values()))
        self.pipeline.save()
        self.refresh()
        self.list.setCurrentRow(rows[0], QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self.status.setText(f'Combined {len(rows)} stills into one. Generate its image when ready.')

    def start_prompts(self):
        if self.job:
            return
        self.save_settings()
        if not self.sentences:
            return
        try:
            connection = Connection(provider=self.config['provider'], model=self.config['model'],
                                    endpoint=self.config['endpoint'], api_key=read_api_key(self.config['api_key_file']))
            connection.validate()
            if not self.config['style'].strip():
                raise ValueError('Enter an art direction in Settings → Stills.')
        except Exception as exc:
            self.status.setText(str(exc)); return
        directory = self.pipeline.path.parent / 'stills' / 'prompts'
        self.start_task(dict(command='prompts', text=self.narration,
            output=directory / f'{self.board_key}.md', connection=connection, style=self.config['style'],
            sentences=list(self.sentences)))

    def start_images(self, mode):
        if self.job:
            return
        self.save_settings()
        if mode == 'missing':
            ids = [s.id for s in self.sentences]
        elif mode == 'all':
            ids = sorted(self.shots)
        else:
            ids = sorted(self.sentences[self.list.row(item)].id for item in self.list.selectedItems())
        shots = [self.shots[i] for i in ids if i in self.shots]
        if mode != 'regenerate':
            shots = [s for s in shots if not image_exists(self.state['images'], self.current_source, s)]
        missing = [s for s in self.sentences if s.id in ids and s.id not in self.shots]
        if not shots and not missing:
            scope = 'the transcript' if mode in ('all', 'missing') else 'this selection'
            self.status.setText(f'No pending stills in {scope}. Use Regenerate for a new version.'); return
        try:
            connection = dict(api_key=read_api_key(self.config['api_key_file']), model=self.config['image_model'],
                              endpoint=self.config['image_endpoint'], size=self.config['size'], quality=self.config['quality'])
            if not connection['api_key']:
                raise ValueError('Choose an API key file in Settings → Stills, or set OPENAI_API_KEY before launching.')
            Connection(api_key=connection['api_key'], model=connection['model'], endpoint=connection['endpoint']).validate()
            prompt_task = {}
            if missing:
                prompt_connection = Connection(provider=self.config['provider'], model=self.config['model'],
                    endpoint=self.config['endpoint'], api_key=connection['api_key'])
                prompt_connection.validate()
                if not self.config['style'].strip():
                    raise ValueError('Enter an art direction in Settings → Stills.')
                selection_key = prompt_key(self.board_key, [s.id for s in missing])
                prompt_task = dict(text=self.narration,
                    output=self.pipeline.path.parent / 'stills' / 'prompts' / f'{selection_key}.md',
                    prompt_connection=prompt_connection, style=self.config['style'], sentences=missing,
                    groups={g[0]: g for g in self.groups})
        except Exception as exc:
            self.status.setText(str(exc)); return
        self.start_task(dict(command='images', shots=shots, source=self.current_source,
                            directory=self.pipeline.path.parent / 'stills' / 'images', connection=connection,
                            **prompt_task))

    def start_task(self, task):
        self.job = task['command']
        self.error = None
        self.worker = StillsWorker(task, self)
        self.worker.progress.connect(self.progress)
        self.worker.prompts.connect(self.accept_prompts)
        self.worker.image.connect(self.accept_image)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.finished)
        self.bar.setRange(0, 0)
        self.status.setText('Starting generation…')
        self.update_buttons()
        self.worker.start()

    def progress(self, message, done, total):
        self.status.setText(message)
        self.bar.setRange(0, total)
        self.bar.setValue(done)

    def accept_prompts(self, board):
        groups = {g[0]: g for g in self.groups}
        board = dict(board, shots=[dict(s, sentence_ids=groups.get(s['sentence_id'], [s['sentence_id']]))
                                  for s in board['shots']])
        if self.job == 'images':
            shots = dict(self.shots)
            shots.update({s['sentence_id']: s for s in board['shots']})
            board = dict(self.state['boards'].get(self.board_key, {}),
                         shots=[shots[i] for i in sorted(shots)])
        self.state['boards'][self.board_key] = board
        self.shots = {s['sentence_id']: s for s in board['shots']}
        self.pipeline.save()
        self.render_list()

    def accept_image(self, image):
        self.state['images'].append(image)
        self.pipeline.save()
        self.render_list()
        self.render_gallery()

    def failed(self, message):
        self.error = message
        self.status.setText(message)

    def finished(self):
        cancelled = self.worker.cancelled.is_set()
        self.job = None
        self.bar.setRange(0, 1)
        self.bar.setValue(1)
        if not self.error:
            self.status.setText('Stopped. Completed work is saved.' if cancelled else 'Generation complete. Saved to the project.')
        if not self.error and not cancelled:
            ring_bell()
        self.worker.deleteLater()
        self.worker = None
        self.refresh()

    def cancel_job(self):
        if self.worker:
            self.worker.cancelled.set()
            self.status.setText('Stopping after the active request finishes; completed work will be saved.')
            self.cancel.setEnabled(False)
