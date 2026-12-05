"""Leveled narration, animated still preview, and portable Kdenlive handoff."""
import json
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, QUrl, QTimer, Signal, QThread, QRectF
from PySide6.QtGui import QColor, QPainter, QPixmap, QDesktopServices
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog,
    QScrollArea, QSlider, QDoubleSpinBox)

from .pipeline import fingerprint
from .video import (RenderPlan, build_plan, check_current, validate_plan, MOVEMENTS, camera_for)
from .kdenlive_export import export_kdenlive, camera_rectangle
from .notifications import ring_bell
from .stills import image_prompt, prompt_key, read_api_key, transcript_text
from .storyboard.provider import Connection
from .storyboard.direction import DEFAULT_STYLE


def clock_label(seconds):
    return f'{int(seconds // 60):02d}:{seconds % 60:06.3f}'


class VideoCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 180)
        self.plan = None
        self.frame = 0
        self.images = {}

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if not self.plan:
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Build a timeline to preview the video')
            return
        plan = self.plan
        clip = next((s for s in plan.segments if s.start_frame <= self.frame < s.end_frame), plan.segments[-1])
        pixmap = self.images.get(clip.source_path)
        if pixmap is None:
            pixmap = QPixmap(clip.source_path)
            if len(self.images) >= 3:
                self.images.clear()
            self.images[clip.source_path] = pixmap
        if pixmap.isNull():
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Still image is missing or cannot be read')
            return
        scale = min(self.width() / plan.settings.width, self.height() / plan.settings.height)
        target = QRectF((self.width() - plan.settings.width * scale) / 2,
                        (self.height() - plan.settings.height * scale) / 2,
                        plan.settings.width * scale, plan.settings.height * scale)
        painter.setClipRect(target)
        x, y, w, h = camera_rectangle(clip, (pixmap.width(), pixmap.height()),
                                    min(clip.frames - 1, max(0, self.frame - clip.start_frame)))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(QRectF(target.x() + x * scale, target.y() + y * scale, w * scale, h * scale),
                           pixmap, QRectF(pixmap.rect()))


class VideoTimeline(QWidget):
    seek = Signal(int)

    def __init__(self):
        super().__init__()
        self.plan = None
        self.frame = 0
        self.pixels_per_second = 35
        self.setFixedHeight(142)
        self.thumbnails = {}

    def update_size(self):
        duration = self.plan.audio_duration if self.plan else 10
        self.setMinimumWidth(max(600, int(duration * self.pixels_per_second)))
        self.update()

    def mousePressEvent(self, event):
        if self.plan:
            self.seek.emit(min(self.plan.segments[-1].end_frame - 1,
                               max(0, round(event.position().x() / self.pixels_per_second * self.plan.settings.frame_rate))))

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#20252c'))
        if not self.plan:
            return
        fps = self.plan.settings.frame_rate
        scale = self.pixels_per_second / fps
        visible = event.rect()
        step = max(1, round(90 / self.pixels_per_second))
        for second in range(max(0, int(visible.left() / self.pixels_per_second) // step * step),
                            min(int(self.plan.audio_duration) + 1, int(visible.right() / self.pixels_per_second) + step), step):
            x = second * self.pixels_per_second
            p.setPen(QColor('#b7c4d6'))
            p.drawText(QRectF(x + 3, 0, 100, 22), clock_label(second))
        for clip in self.plan.segments:
            rect = QRectF(clip.start_frame * scale, 26, clip.frames * scale, 78)
            if not rect.intersects(QRectF(visible)):
                continue
            p.save()
            p.setClipRect(rect.adjusted(1, 1, -1, -1))
            p.fillRect(rect, QColor('#315470'))
            pixmap = self.thumbnails.get(clip.source_path)
            if pixmap is None:
                pixmap = QPixmap(clip.source_path).scaled(100, 52, Qt.AspectRatioMode.KeepAspectRatio,
                                                        Qt.TransformationMode.SmoothTransformation)
                self.thumbnails[clip.source_path] = pixmap
            p.drawPixmap(int(rect.x() + 3), 29, pixmap)
            p.setPen(Qt.GlobalColor.white)
            p.drawText(QRectF(rect.x() + 4, 83, rect.width(), 20), f'{clip.sentence_id} · {clip.movement}')
            p.restore()
            p.setPen(QColor('#a3b7c9'))
            p.drawRect(rect)
        p.fillRect(QRectF(0, 112, self.plan.segments[-1].end_frame * scale, 25), QColor('#35654a'))
        p.setPen(Qt.GlobalColor.white)
        p.drawText(visible.left() + 5, 130, 'Leveled narration')
        p.setPen(QColor('#ffcb65'))
        p.drawLine(int(self.frame * scale), 0, int(self.frame * scale), self.height())


class VideoExportWorker(QThread):
    message = Signal(str)
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, plan, directory, parent, *, connection=None, narration=None):
        super().__init__(parent)
        self.plan, self.directory = plan, directory
        self.connection, self.narration = connection, narration
        self.cancelled = Event()

    def run(self):
        try:
            result = export_kdenlive(self.plan, self.directory, cancel=self.cancelled,
                                     progress=self.message.emit, connection=self.connection,
                                     narration=self.narration)
            self.succeeded.emit(str(result))
        except Exception as exc:
            self.failed.emit(str(exc))


class VideoTab(QWidget):
    def __init__(self, pipeline):
        super().__init__()
        self.pipeline = pipeline
        self.plan = None
        self.job = None
        self.worker = None
        self.state = pipeline.data.setdefault('video', {})
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.audio.setVolume(1)
        self.player.errorOccurred.connect(lambda error, message: self.status.setText('Playback: ' + message))
        layout = QVBoxLayout(self)
        self.info = QLabel('Build a timeline from the current leveled audio and generated sentence stills. Latest versions are selected initially.')
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        row = QHBoxLayout()
        self.build = QPushButton('Build Timeline from Stills + Leveled Audio')
        self.build.clicked.connect(self.build_timeline)
        row.addWidget(self.build)
        self.export = QPushButton('Export to Kdenlive…')
        self.export.clicked.connect(self.export_project)
        row.addWidget(self.export)
        self.cancel_button = QPushButton('Cancel Export')
        self.cancel_button.clicked.connect(self.cancel_job)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)
        self.canvas = VideoCanvas()
        layout.addWidget(self.canvas, 1)
        row = QHBoxLayout()
        self.play = QPushButton('Play / Pause')
        self.play.clicked.connect(self.toggle_play)
        row.addWidget(self.play)
        self.stop = QPushButton('Stop')
        self.stop.clicked.connect(self.stop_playback)
        row.addWidget(self.stop)
        self.position = QSlider(Qt.Orientation.Horizontal)
        self.position.sliderMoved.connect(self.seek)
        row.addWidget(self.position, 1)
        self.time = QLabel('00:00.000')
        row.addWidget(self.time)
        row.addWidget(QLabel('Timeline zoom'))
        zoom = QSlider(Qt.Orientation.Horizontal)
        zoom.setRange(5, 150)
        zoom.setValue(35)
        zoom.setMaximumWidth(140)
        zoom.valueChanged.connect(self.zoom)
        row.addWidget(zoom)
        layout.addLayout(row)
        self.timeline = VideoTimeline()
        self.timeline.seek.connect(self.seek)
        scroll = QScrollArea()
        scroll.setWidget(self.timeline)
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(167)
        layout.addWidget(scroll)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['Still / sentence', 'Start (s)', 'End', 'Camera movement', 'Image version'])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(150)
        self.table.cellClicked.connect(lambda row, column: self.seek(self.plan.segments[row].start_frame) if self.plan else None)
        layout.addWidget(self.table)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        if self.state.get('plan'):
            try:
                self.plan = RenderPlan.from_dict(self.state['plan'])
                check_current(self.pipeline, self.plan)
                validate_plan(self.plan)
                self.install_plan()
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.plan = None
                self.status.setText(str(exc))
        self.update_buttons()

    def zoom(self, value):
        self.timeline.pixels_per_second = value
        self.timeline.update_size()

    def refresh(self):
        if self.plan and not self.job:
            try:
                check_current(self.pipeline, self.plan)
            except (ValueError, OSError) as exc:
                self.player.stop()
                self.plan = self.canvas.plan = self.timeline.plan = None
                self.table.setRowCount(0)
                self.canvas.update()
                self.timeline.update()
                self.status.setText(str(exc))
        self.update_buttons()

    def update_buttons(self):
        self.build.setEnabled(not self.job)
        self.export.setEnabled(bool(self.plan) and not self.job)
        self.play.setEnabled(bool(self.plan) and not self.job)
        self.stop.setEnabled(bool(self.plan))
        self.cancel_button.setEnabled(bool(self.job))
        self.table.setEnabled(not self.job)

    def save(self):
        self.state['plan'] = self.plan.to_dict()
        self.pipeline.save()

    def build_timeline(self):
        self.player.stop()
        try:
            plan = build_plan(self.pipeline)
            # Preserve camera choices when rebuilding against updated audio.
            previous = self.plan
            if previous is None and self.state.get('plan'):
                try:
                    previous = RenderPlan.from_dict(self.state['plan'])
                except (ValueError, KeyError, TypeError):
                    previous = None
            if previous and previous.source_key == plan.source_key:
                old = {s.sentence_id: s for s in previous.segments}
                for clip in plan.segments:
                    if clip.sentence_id in old:
                        clip.movement = old[clip.sentence_id].movement
                        clip.camera = camera_for(clip.movement)
            self.plan = plan
            self.save()
            self.install_plan()
            self.status.setText('Timeline saved · 1920 × 1080 · 30 fps. Click the timeline to seek; edit start times, camera movement, or image versions below.')
        except Exception as exc:
            self.status.setText(str(exc))
        self.update_buttons()

    def install_plan(self):
        self.canvas.plan = self.timeline.plan = self.plan
        self.canvas.images.clear()
        self.timeline.thumbnails.clear()
        self.timeline.update_size()
        self.position.setRange(0, self.plan.segments[-1].end_frame - 1)
        self.player.setSource(QUrl.fromLocalFile(self.plan.audio_path))
        self.render_table()
        self.seek(0)

    def render_table(self):
        self.table.setRowCount(len(self.plan.segments))
        fps = self.plan.settings.frame_rate
        for row, clip in enumerate(self.plan.segments):
            item = QTableWidgetItem(f'{clip.sentence_id:03d} · {clip.text}')
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            item.setToolTip(clip.text)
            self.table.setItem(row, 0, item)
            start = QDoubleSpinBox()
            start.setDecimals(3)
            start.setSingleStep(1 / fps)
            start.setRange((self.plan.segments[row - 1].start_frame + 1) / fps if row else 0,
                           (clip.end_frame - 1) / fps if row else 0)
            start.setValue(clip.start_frame / fps)
            start.setEnabled(row > 0)
            start.editingFinished.connect(lambda r=row, spin=start: self.change_start(r, spin.value()))
            self.table.setCellWidget(row, 1, start)
            end = QTableWidgetItem(clock_label(clip.end_frame / fps))
            end.setFlags(end.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, 2, end)
            movement = QComboBox()
            movement.addItems(MOVEMENTS)
            movement.setCurrentText(clip.movement)
            movement.currentTextChanged.connect(lambda text, r=row: self.change_movement(r, text))
            self.table.setCellWidget(row, 3, movement)
            versions = QComboBox()
            groups = self.pipeline.data.get('stills', {}).get('groups', {}).get(self.plan.source_key, [])
            ids = next((g for g in groups if g[0] == clip.sentence_id), [clip.sentence_id])
            for index, image in enumerate(self.pipeline.data.get('stills', {}).get('images', [])):
                if (image['source'] == self.plan.source_key and image['sentence_id'] == clip.sentence_id
                        and image.get('sentence_ids', [image['sentence_id']]) == ids and Path(image['path']).is_file()):
                    versions.addItem(image.get('created', f'Version {index + 1}'), image['path'])
            if versions.findData(clip.source_path) < 0:
                versions.addItem('Saved version', clip.source_path)
            versions.setCurrentIndex(versions.findData(clip.source_path))
            versions.currentIndexChanged.connect(lambda index, r=row, combo=versions: self.change_image(r, combo.currentData()))
            self.table.setCellWidget(row, 4, versions)
        self.table.resizeColumnsToContents()

    def change_start(self, row, seconds):
        if row == 0:
            return
        frame = round(seconds * self.plan.settings.frame_rate)
        frame = max(self.plan.segments[row - 1].start_frame + 1, min(frame, self.plan.segments[row].end_frame - 1))
        self.plan.segments[row].start_frame = self.plan.segments[row - 1].end_frame = frame
        self.save()
        QTimer.singleShot(0, self.render_table)
        self.tick()

    def change_movement(self, row, text):
        clip = self.plan.segments[row]
        clip.movement, clip.camera = text, camera_for(text)
        self.save()
        self.tick()

    def change_image(self, row, path):
        try:
            clip = self.plan.segments[row]
            checksum = fingerprint(path)
            clip.source_path, clip.source_fingerprint = path, checksum
            self.save()
            self.tick()
        except OSError as exc:
            self.status.setText(str(exc))

    def seek(self, frame):
        if self.plan:
            self.player.setPosition(round(frame * 1000 / self.plan.settings.frame_rate))
            self.canvas.frame = self.timeline.frame = frame
            self.canvas.update()
            self.timeline.update()
            self.position.setValue(frame)
            self.time.setText(clock_label(frame / self.plan.settings.frame_rate))

    def tick(self):
        if self.plan:
            frame = min(self.plan.segments[-1].end_frame - 1,
                        round(self.player.position() * self.plan.settings.frame_rate / 1000))
            self.canvas.frame = self.timeline.frame = frame
            if not self.position.isSliderDown():
                self.position.setValue(frame)
            self.time.setText(clock_label(self.player.position() / 1000))
            self.canvas.update()
            self.timeline.update()

    def stop_playback(self):
        self.player.stop()
        self.seek(0)

    def toggle_play(self):
        try:
            check_current(self.pipeline, self.plan)
            validate_plan(self.plan)
            if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                self.player.pause()
            else:
                self.player.play()
        except Exception as exc:
            self.player.stop()
            self.status.setText(str(exc))

    def export_project(self):
        try:
            check_current(self.pipeline, self.plan)
            validate_plan(self.plan)
            stills = self.pipeline.data.get('stills', {})
            settings = dict(provider='openai', model='gpt-5.1',
                            endpoint='https://api.openai.com/v1', style=DEFAULT_STYLE)
            settings.update(stills.get('settings', {}))
            identity = {k: settings[k] for k in ('provider', 'model', 'endpoint', 'style')}
            groups = stills.get('groups', {}).get(self.plan.source_key, [])
            if groups:
                identity['groups'] = groups
            board = stills.get('boards', {}).get(prompt_key(self.plan.source_key, identity), {})
            # Settings may have changed since these images were generated.
            selected_paths = {s.source_path for s in self.plan.segments}
            selected_prompts = {image['prompt'] for image in stills.get('images', [])
                                if image['path'] in selected_paths and image.get('prompt')}
            for candidate in reversed(list(stills.get('boards', {}).values())):
                if candidate.get('model') and any(image_prompt(shot) in selected_prompts
                                                  for shot in candidate.get('shots', [])):
                    board = candidate
                    break
            connection = Connection(
                provider=board.get('provider', settings['provider']),
                model=board.get('model', settings['model']),
                endpoint=board.get('endpoint', settings['endpoint']),
                api_key=read_api_key(settings.get('api_key_file', '')))
            connection.validate()
            narration = transcript_text(json.loads(Path(
                self.pipeline.export_input['transcript_path']).read_text(encoding='utf-8')))
        except Exception as exc:
            self.status.setText(str(exc))
            return
        folder = QFileDialog.getExistingDirectory(self, 'Choose folder for Kdenlive package',
            self.state.get('export_folder', str(self.pipeline.path.parent)),
            options=QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontUseNativeDialog)
        if not folder:
            return
        self.state['export_folder'] = folder
        self.pipeline.save()
        directory = Path(folder) / 'Talk Talk Video'
        number = 2
        while directory.exists():
            directory = Path(folder) / f'Talk Talk Video {number}'
            number += 1
        self.player.stop()
        self.job = 'export'
        self.worker = VideoExportWorker(RenderPlan.from_dict(self.plan.to_dict()), directory, self,
                                        connection=connection, narration=narration)
        self.worker.message.connect(self.status.setText)
        self.worker.failed.connect(self.status.setText)
        self.worker.succeeded.connect(self.export_done)
        self.worker.finished.connect(self.export_finished)
        self.update_buttons()
        self.worker.start()

    def export_done(self, path):
        self.status.setText(f'Kdenlive project and Title_&_About.txt exported: {path}')
        ring_bell()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))

    def export_finished(self):
        self.job = None
        self.worker.deleteLater()
        self.worker = None
        self.update_buttons()

    def cancel_job(self):
        if self.worker:
            self.worker.cancelled.set()
            self.status.setText('Cancelling export…')
