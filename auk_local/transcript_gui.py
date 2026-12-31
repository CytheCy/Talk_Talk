"""Shared transcript navigation for filler and pause review."""
from PySide6.QtCore import QSignalBlocker, Qt, QUrl
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import QTextBrowser

from .unwanted_gui import UnwantedTab


class TranscriptView(QTextBrowser):
    def mouseDoubleClickEvent(self, event):
        href = self.anchorAt(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton and href.startswith('word:'):
            self.anchorClicked.emit(QUrl(href))
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class TranscriptTab(UnwantedTab):
    def __init__(self, pipeline, parent=None):
        super().__init__(pipeline, parent)
        self.transcript_view = TranscriptView()
        self.transcript_view.setOpenLinks(False)
        self.transcript_view.anchorClicked.connect(self.word_clicked)
        self.pending_word_seek = None
        self.player.mediaStatusChanged.connect(self.media_ready)

    def word_event(self, word):
        return next((e for e in self.events if word['id'] in e.word_ids), None)

    def word_clicked(self, url):
        transcript = self.pipeline.data.get('transcript')
        if not self.audio or not transcript or transcript['source_id'] != self.audio['id']:
            return
        identifier = url.path()
        words = transcript['words']
        for index, word in enumerate(words):
            if word['id'] == identifier:
                self.select_word(words, index)
                return

    def select_word(self, words, index):
        word = words[index]
        event = self.word_event(word)
        if event:
            # A row click seeks to the event boundary, which can differ from this word.
            with QSignalBlocker(self.table):
                self.select_id(event.id)
            if self.wave.duration:
                self.wave.navigate(event)

        self.seek_word(word['start'])

    def seek_word(self, start):
        self.reveal_position(start)
        source = QUrl.fromLocalFile(self.audio['path'])
        if self.player.source() != source:
            self.player.setSource(source)
        if self.player.mediaStatus() == QMediaPlayer.MediaStatus.LoadingMedia:
            # Qt ignores setPosition until the source (e.g. after a preview) is loaded.
            self.pending_word_seek = (source, start)
            self.stop_at = None
        else:
            self.seek(start)

    def media_ready(self, status):
        if self.pending_word_seek is None:
            return
        source, start = self.pending_word_seek
        if status in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia):
            self.pending_word_seek = None
            if self.player.source() == source:
                self.seek(start)
        elif status in (QMediaPlayer.MediaStatus.InvalidMedia, QMediaPlayer.MediaStatus.NoMedia):
            self.pending_word_seek = None

    def reveal_position(self, start):
        wave = self.wave
        if wave.duration > wave.span:
            limit = wave.duration - wave.span
            if not wave.offset <= start < wave.offset + wave.span:
                wave.offset = max(0, min(limit, start - wave.span / 2))
            with QSignalBlocker(self.scroll):
                self.scroll.setValue(round(self.scroll.maximum() * wave.offset / limit))
        wave.update()
