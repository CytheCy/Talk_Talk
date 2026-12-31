"""Filler review reuses the Stage 2 waveform, transport, worker and decision controls."""
from dataclasses import asdict
import html
import json
import os
from pathlib import Path
from time import monotonic

from PySide6.QtCore import Qt, QUrl, QSignalBlocker
from PySide6.QtGui import QColor, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QVBoxLayout, QGridLayout, QFormLayout, QDialog, QDialogButtonBox,
    QComboBox, QCheckBox, QLabel, QLineEdit, QPushButton, QTextEdit,
    QTableWidget, QTableWidgetItem, QFileDialog, QInputDialog, QMessageBox)
from auk_local.notifications import ring_bell
from .transcript_gui import TranscriptTab
from .unwanted_gui import ROOT, button, spin
from .pipeline import Event, atomic_json
from .transcription_worker import model_files_present
from .fillers import (CATEGORIES, default_dictionary, validate_dictionary, import_dictionary,
    export_dictionary, FillerSettings, detect, conflicts)


class FillerTab(TranscriptTab):
    stage='fillers'
    events_key='filler_events'
    settings_key='filler_settings'
    categories=CATEGORIES
    runtime='.venv-transcription'
    worker_module='auk_local.transcription_worker'
    setup_script='scripts/setup_transcription.sh'

    def __init__(self,pipeline,parent=None):
        super().__init__(pipeline,parent)
        self.detection_group.hide()
        self.detect_button.setText('Detect Filler Words')
        self.cancel_button.setText('Cancel Transcription')
        self.clear_button.setText('Clear Detections')
        self.table.setColumnCount(9)
        self.table.setHorizontalHeaderLabels(['Include','Word or Phrase','Category','Start','End','Duration','Confidence','Review Status','Action'])
        self.filter_text.setPlaceholderText('Filter phrase, category, review status…')
        layout=self.layout()
        controls=QHBoxLayout()
        self.transcribe_button=button(controls,'Transcribe Audio',self.transcribe)
        button(controls,'Clear Transcript',self.clear_transcript)
        layout.insertLayout(4,controls)
        search=QHBoxLayout()
        self.transcript_search=QLineEdit(placeholderText='Search the verbatim transcript…')
        search.addWidget(self.transcript_search)
        button(search,'Find Next',self.find_word)
        layout.insertLayout(5,search)
        self.word_ranges={}
        self.transcript_view.setMinimumHeight(140)
        self.transcript_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.transcript_view.customContextMenuRequested.connect(self.transcript_menu)
        layout.insertWidget(6,self.transcript_view)
        previews=QHBoxLayout()
        for action in ('Keep','Remove','Silence','Reduce Volume'):
            button(previews,'Preview '+('Original' if action=='Keep' else action),lambda checked=False,a=action:self.preview(a))
        button(previews,'Approve Detection',lambda:self.review(True))
        button(previews,'Reject Detection',lambda:self.review(False))
        layout.addLayout(previews)
        # Shared input is selected in the Unwanted Sounds tab.
        for w in self.findChildren(QPushButton):
            if w.text()=='Reopen Processed Audio…':
                w.hide()
        self.create_settings()
        self.update_model_label()
        self.create_model_settings()
        self.refresh()

    def create_settings(self):
        self.settings_dialog=QDialog(self)
        self.settings_dialog.setWindowTitle('Filter Words')
        layout=QVBoxLayout(self.settings_dialog)
        controls=QHBoxLayout()
        button(controls,'Model Settings',self.model_settings)
        button(controls,'Edit Filler Dictionary',self.dictionary_editor)
        self.model_label=QLabel()
        controls.addWidget(self.model_label)
        layout.addLayout(controls)
        stored=self.pipeline.data.get(self.settings_key,{})
        options=QGridLayout()
        self.kind_checks={}
        for i,category in enumerate(CATEGORIES):
            check=QCheckBox(category)
            check.setChecked(category in stored.get('categories',CATEGORIES))
            check.toggled.connect(self.save_settings)
            self.kind_checks[category]=check
            options.addWidget(check,i//3,i%3)
        layout.addLayout(options)
        limits=QFormLayout()
        self.min_conf=spin(stored.get('minimum_confidence',0))
        self.min_conf.setToolTip('Model scores are not calibrated probabilities. Missing confidence always requires review.')
        self.filler_padding=spin(stored.get('padding',0),0,.2)
        for label,w in [('Minimum confidence',self.min_conf),('Padding (s)',self.filler_padding)]:
            limits.addRow(label,w)
            w.valueChanged.connect(self.save_settings)
        layout.addLayout(limits)
        self.auto_vocal=QCheckBox('Auto-select unambiguous vocal fillers')
        self.auto_vocal.setChecked(stored.get('auto_select',False))
        self.protect_adjacent=QCheckBox('Protect adjacent words')
        self.protect_adjacent.setChecked(stored.get('protect_adjacent',True))
        for w in (self.auto_vocal,self.protect_adjacent):
            layout.addWidget(w)
            w.toggled.connect(self.save_settings)
        layout.addWidget(QLabel('Ambiguous detections always require review'))
        self.layout().removeItem(self.transfer_layout)
        layout.addLayout(self.transfer_layout)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.settings_dialog.reject)
        layout.addWidget(buttons)

    def settings_data(self):
        if not hasattr(self,'kind_checks'):
            return self.pipeline.data.get(self.settings_key,{})
        return dict(categories=[c for c,w in self.kind_checks.items() if w.isChecked()],
            minimum_confidence=self.min_conf.value(),padding=self.filler_padding.value(),
            auto_select=self.auto_vocal.isChecked(),protect_adjacent=self.protect_adjacent.isChecked())

    def save_settings(self,*_):
        if hasattr(self,'protect_adjacent'):
            self.pipeline.data[self.settings_key]=self.settings_data()
            self.pipeline.save()

    def transcription_settings(self):
        return self.pipeline.data.get('transcription_settings',dict(model='small',backend='ct2',language='en'))

    def update_model_label(self):
        s=self.transcription_settings()
        self.model_label.setText(f"{s['model']} · {s['backend']} · CPU · {s['language']}")

    def create_model_settings(self):
        dialog=QDialog(self.settings_dialog);dialog.setWindowTitle('Model Settings')
        self.model_settings_dialog=dialog
        form=QFormLayout(dialog)
        model=QComboBox();model.addItems(['small','medium','turbo'])
        backend=QComboBox();backend.addItems(['ct2','transformers'])
        timing=QComboBox();timing.addItems(['attention','forced_aligner'])
        timing.setCurrentText(self.transcription_settings().get('timing','attention'))
        language=QLineEdit(self.transcription_settings().get('language','en'))
        model.setCurrentText(self.transcription_settings()['model'])
        backend.setCurrentText(self.transcription_settings()['backend'])
        form.addRow('Word alignment',timing)
        form.addRow('CrisperWhisper 2.0',model);form.addRow('Backend (INT8 / FP32)',backend);form.addRow('Language',language)
        form.addRow(QLabel('CPU execution. Install the selected model before offline use.\nStandard weights: non-commercial research license.\nAttention or optional English forced alignment; review uncertain boundaries.'))
        # Reuse the worker's button so its enabled state follows active jobs.
        form.addRow(self.install_button)
        self.install_button.clicked.disconnect(self.install)
        def save():
            self.pipeline.data['transcription_settings']=dict(model=model.currentText(),backend=backend.currentText(),language=language.text().strip() or 'en',timing=timing.currentText())
            self.pipeline.save();self.update_model_label()
        def install():
            save()
            self.install()
        self.install_button.clicked.connect(install)
        form.addRow(QLabel('Install / Verify Model saves the selected model settings.'))
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(save)
        buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);form.addRow(buttons)
        def reset():
            settings=self.transcription_settings()
            model.setCurrentText(settings['model']);backend.setCurrentText(settings['backend'])
            timing.setCurrentText(settings.get('timing','attention'))
            language.setText(settings.get('language','en'))
        self.reset_model_settings=reset

    def model_settings(self):
        self.reset_model_settings()
        self.model_settings_dialog.exec()

    def dictionary(self):
        return self.pipeline.data.get('filler_dictionary',default_dictionary())

    def dictionary_editor(self):
        dialog=QDialog(self.settings_dialog);dialog.setWindowTitle('Filler dictionary');dialog.resize(850,550)
        layout=QVBoxLayout(dialog);table=QTableWidget(0,5)
        table.setHorizontalHeaderLabels(['Word or phrase','Category','Enabled','Requires review','Proposed action'])
        layout.addWidget(table)
        status=QLabel();layout.addWidget(status)
        def populate(entries):
            table.setRowCount(0)
            for entry in entries:
                row=table.rowCount();table.insertRow(row)
                table.setItem(row,0,QTableWidgetItem(entry['text']))
                for col,choices,value in [(1,CATEGORIES,entry['category']),(4,('Remove','Silence','Reduce Volume','Keep'),entry['action'])]:
                    w=QComboBox();w.addItems(choices);w.setCurrentText(value);table.setCellWidget(row,col,w)
                for col,key in [(2,'enabled'),(3,'requires_review')]:
                    w=QCheckBox();w.setChecked(entry[key]);table.setCellWidget(row,col,w)
        def collect():
            return validate_dictionary([dict(text=table.item(r,0).text(),category=table.cellWidget(r,1).currentText(),
                enabled=table.cellWidget(r,2).isChecked(),requires_review=table.cellWidget(r,3).isChecked(),
                action=table.cellWidget(r,4).currentText()) for r in range(table.rowCount())])
        populate(self.dictionary())
        actions=QHBoxLayout();layout.addLayout(actions)
        def add_entry():
            entries=[dict(text=table.item(r,0).text(),category=table.cellWidget(r,1).currentText(),enabled=table.cellWidget(r,2).isChecked(),requires_review=table.cellWidget(r,3).isChecked(),action=table.cellWidget(r,4).currentText()) for r in range(table.rowCount())]
            populate(entries+[dict(text='new phrase',category='Filler phrases',enabled=True,requires_review=True,action='Remove')])
        button(actions,'Add',add_entry)
        button(actions,'Delete',lambda:table.removeRow(table.currentRow()))
        button(actions,'Restore Defaults',lambda:populate(default_dictionary()))
        def transfer(export):
            path,_=(QFileDialog.getSaveFileName if export else QFileDialog.getOpenFileName)(dialog,'Dictionary JSON','','JSON (*.json)')
            if path:
                try:
                    if export: export_dictionary(path,collect())
                    else: populate(import_dictionary(path))
                except (ValueError,OSError,KeyError,TypeError) as exc: status.setText(str(exc))
        button(actions,'Import JSON',lambda:transfer(False));button(actions,'Export JSON',lambda:transfer(True))
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Save|QDialogButtonBox.StandardButton.Cancel)
        def save():
            try:
                self.pipeline.data['filler_dictionary']=collect();self.pipeline.save();dialog.accept()
            except (ValueError,KeyError,TypeError) as exc: status.setText(str(exc))
        buttons.accepted.connect(save);buttons.rejected.connect(dialog.reject);layout.addWidget(buttons)
        dialog.exec()

    def load(self,path,kind='restore'):
        # Stage 2 alone owns input changes; both reviews inspect the exact same file.
        if not self.pipeline.active or str(Path(path).resolve())!=self.pipeline.active['path']:
            return
        self.audio=self.pipeline.active
        self.events=[Event(**e) for e in self.pipeline.data.get(self.events_key,[])]
        super().load(path,'restore')

    def invalidate(self):
        if self.busy():
            self.cancel();self.worker.waitForFinished(3000)
        self.stop();self.audio=None;self.events=[]
        self.wave.peaks=[];self.wave.duration=0
        self.refresh()
        self.info.setText('Use the unchanged denoised input from Unwanted Sounds.')

    def start_worker(self,command,arguments,resume_settings=None):
        if self.busy():
            self.status.setText('Wait for the active worker or cancel it.');return
        interpreter=ROOT/('.venv' if command=='preview' else self.runtime)/'bin/python'
        if command=='install':
            self.status.setText('Installing or verifying the transcription runtime and model…')
            invocation=['/bin/bash',str(ROOT/self.setup_script),*map(str,arguments)]
        else:
            if not os.access(interpreter,os.X_OK):
                self.status.setText('Missing audio runtime. Check your installation.');return
            invocation=[str(interpreter),'-m',self.worker_module,command,*map(str,arguments)]
        self.job=(command,self.audio['id'] if self.audio else None,resume_settings)
        self.job_revision=self.revision;self.cancelled=False;self.error='';self.pending=b'';self.started=monotonic()
        self.worker.setWorkingDirectory(str(ROOT))
        self.detect_button.setEnabled(False);self.transcribe_button.setEnabled(False);self.install_button.setEnabled(False)
        self.cancel_button.setEnabled(True);self.progress.setValue(0)
        if command=='transcribe':
            self.status.setText('Starting transcription…')
            self.pipeline.data['stages'].setdefault('fillers',{}).update(status='analyzing')
            self.pipeline.save()
        self.worker.start('/usr/bin/setsid',invocation)

    def install(self, *, resume=False):
        settings=self.transcription_settings()
        self.start_worker('install',[settings['model'],settings.get('timing','attention')],
                          settings.copy() if resume else None)

    def transcribe(self):
        if not self.audio:
            self.status.setText('Choose processed input audio in Unwanted Sounds first.');return
        if self.busy():
            self.status.setText('Wait for the active worker or cancel it.');return
        if not self.source_unchanged(): return
        settings=self.transcription_settings()
        existing=self.pipeline.data.get('transcript')
        if existing and existing['source_id']==self.audio['id'] and existing['settings']==settings:
            self.status.setText('Using saved transcript for this audio and model settings.');self.refresh();return
        if not os.access(ROOT/self.runtime/'bin/python',os.X_OK) or not model_files_present(settings):
            answer=QMessageBox.question(self,'Set up Filter Words',
                f"Download and install the missing CrisperWhisper {settings['model']} components, then transcribe this audio? "
                "Your audio stays on this computer. The model is licensed for non-commercial research.")
            if answer==QMessageBox.StandardButton.Yes:
                self.install(resume=True)
            else:
                self.status.setText('To install later, open Settings → Filter Words → Model Settings → Install / Verify Model.')
            return
        self.begin_transcription(settings)

    def begin_transcription(self,settings):
        atomic_json(self.settings_path,settings)
        self.start_worker('transcribe',[self.audio['path'],self.result_path,self.settings_path])

    def worker_done(self,code,status):
        if hasattr(self,'transcribe_button'): self.transcribe_button.setEnabled(True)
        resume = self.job and self.job[0]=='install' and self.job[2] and not code and not self.cancelled
        if not resume and (not self.job or self.job[0] not in ('transcribe','preview')):
            super().worker_done(code,status);return
        self.read_worker();self.started=None
        self.detect_button.setEnabled(True);self.install_button.setEnabled(True);self.cancel_button.setEnabled(False)
        if resume:
            if (not self.audio or self.audio['id']!=self.job[1] or self.revision!=self.job_revision
                    or self.transcription_settings()!=self.job[2]):
                self.status.setText('Setup complete. Input, settings or decisions changed. Click Transcribe Audio again.')
            elif self.source_unchanged():
                self.begin_transcription(self.job[2])
            return
        if code or self.cancelled:
            self.pipeline.data['stages'].setdefault('fillers',{}).update(status='cancelled' if self.cancelled else 'failed')
            self.pipeline.save()
            if not self.cancelled:
                detail=self.error or bytes(self.worker.readAllStandardError()).decode(errors='replace')[-1800:]
                self.status.setText('Failed: '+detail)
            return
        if not self.audio or self.audio['id']!=self.job[1] or not self.source_unchanged(): return
        try:
            if self.job[0]=='transcribe':
                if self.job_revision!=self.revision:
                    raise ValueError('Decisions changed during transcription; saved results retained for retry.')
                self.pipeline.set_transcript(json.loads(self.result_path.read_text()))
                self.events=[];self.status.setText('Transcript saved. Detect Filler Words to analyze it.');self.progress.setValue(100)
                self.refresh()
                ring_bell()
            else:
                self.player.setSource(QUrl.fromLocalFile(str(self.preview_path)));self.player.play()
        except (ValueError,OSError,KeyError,TypeError) as exc: self.status.setText(str(exc))

    def detect(self):
        if not self.audio or not self.source_unchanged(): return
        transcript=self.pipeline.data.get('transcript')
        if not transcript:
            self.status.setText('Transcribe Audio first.');return
        try:
            events=detect(transcript,self.audio,self.dictionary(),FillerSettings(**self.settings_data()))
            self.events=conflicts(events,self.pipeline.data['events']);self.persist()
            self.status.setText(f'{len(events)} candidates. Ambiguous words require manual approval.')
            ring_bell()
        except (ValueError,KeyError,TypeError) as exc: self.status.setText(str(exc))

    def clear_transcript(self):
        if self.busy(): self.cancel();self.worker.waitForFinished(3000)
        self.pipeline.clear_transcript();self.events=[]
        Path(str(self.result_path)+'.checkpoint.json').unlink(missing_ok=True)
        self.revision+=1;self.refresh()

    def refresh(self):
        if not hasattr(self,'transcript_view'):
            super().refresh();return
        selected=self.selected_event();identifier=selected.id if selected else None
        conflicts(self.events,self.pipeline.data['events'])
        self.table.blockSignals(True);self.table.setSortingEnabled(False);self.table.setRowCount(len(self.events))
        for row,e in enumerate(self.events):
            values=['',e.text or e.category,e.category,e.start,e.end,e.end-e.start,e.score if e.score is not None else 'Unavailable',e.review_status+(' · Conflict' if e.conflicts else '')+(' · Manual' if e.manually_modified else ''),e.action]
            for col,value in enumerate(values):
                item=QTableWidgetItem();item.setData(Qt.ItemDataRole.DisplayRole,round(value,3) if isinstance(value,float) else value)
                item.setData(Qt.ItemDataRole.UserRole,e.id);item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if col==0:
                    item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable);item.setCheckState(Qt.CheckState.Checked if e.enabled else Qt.CheckState.Unchecked)
                self.table.setItem(row,col,item)
        self.table.setSortingEnabled(True);self.table.blockSignals(False)
        self.wave.events=self.events;self.wave.update();self.count.setText(f'{len(self.events)} candidates · {sum(e.enabled for e in self.events)} included')
        self.filter_rows()
        self.clear_word_selection()
        self.word_ranges.clear()
        transcript=self.pipeline.data.get('transcript')
        if transcript and self.audio and transcript['source_id']==self.audio['id']:
            mapping={wid:e for e in self.events for wid in e.word_ids}
            pieces=[]
            for w in transcript['words']:
                e=mapping.get(w['id'])
                style=f'color:{self.transcript_view.palette().text().color().name()};text-decoration:underline'
                if e:
                    color='#bfdfc4' if e.review_status=='approved' and e.enabled else '#eed6d6' if e.review_status=='rejected' or not e.enabled and e.review_status!='pending' else '#ffe4a1'
                    if e.manually_modified and e.method=='manual': color='#d9c8f0'
                    style+=f';color:#222;background-color:{color}'
                pieces.append(f'<a href="word:{w["id"]}" style="{style}" title="{w["start"]:.3f}–{w["end"]:.3f} s">{html.escape(w["text"])}</a>')
            self.transcript_view.setHtml(' '.join(pieces))
            cursor=QTextCursor(self.transcript_view.document())
            cursor.select(QTextCursor.SelectionType.Document)
            underline=QTextCharFormat()
            underline.setUnderlineColor(QColor('#4da3ff'))
            cursor.mergeCharFormat(underline)
            # Use Qt's rendered positions so repeated words and Unicode map to the right anchor.
            fragment_iter=self.transcript_view.document().firstBlock().begin()
            while not fragment_iter.atEnd():
                fragment=fragment_iter.fragment()
                href=fragment.charFormat().anchorHref()
                if href.startswith('word:'):
                    start=fragment.position()
                    self.word_ranges[href[5:]]=(start,start+fragment.length())
                fragment_iter+=1
        else:
            self.transcript_view.setPlainText('No saved transcript. Transcribe the unchanged denoised audio.')
        if identifier: self.select_id(identifier)
        self.highlight_selected_word()

    def filter_rows(self,*_):
        if not hasattr(self,'transcript_view'):
            return
        for row in range(self.table.rowCount()):
            category=self.table.item(row,2).text();text=' '.join(self.table.item(row,c).text() for c in range(1,9)).casefold()
            col=[3,5,6][self.range_field.currentIndex()];value=self.table.item(row,col).data(Qt.ItemDataRole.DisplayRole)
            outside=isinstance(value,(int,float)) and not self.range_min.value()<=value<=self.range_max.value()
            self.table.setRowHidden(row,outside or self.filter_category.currentIndex()>0 and category!=self.filter_category.currentText() or self.filter_text.text().casefold() not in text)

    def transcript_menu(self,pos):
        view=self.transcript_view
        menu=view.createStandardContextMenu(pos)
        transcript=self.pipeline.data.get('transcript')
        href=view.anchorAt(pos)
        remove=None
        words=[]
        if transcript and href.startswith('word:'):
            identifier=href[5:]
            if any(w['id']==identifier for w in self.selected_words):
                words=self.selected_words
            else:
                word=next((w for w in transcript['words'] if w['id']==identifier),None)
                if word:
                    words=[word]
        if words:
            separator=menu.insertSeparator(menu.actions()[0])
            label=f"“{words[0]['text'].replace('&','&&')}”" if len(words)==1 else f"{len(words)} selected words"
            remove=menu.addAction(f"Add {label} to removal list")
            menu.insertAction(separator,remove)
            remove.setEnabled(words[-1]['end']>words[0]['start'])
        chosen=menu.exec(view.viewport().mapToGlobal(pos))
        menu.deleteLater()
        if remove and chosen==remove and transcript is self.pipeline.data.get('transcript'):
            self.add_transcript_removal(words)

    def add_word_removal(self,word):
        self.add_transcript_removal([word])

    def add_transcript_removal(self,words):
        if not self.audio or not self.source_unchanged():
            return
        ids=[w['id'] for w in words]
        start,end=words[0]['start'],words[-1]['end']
        if end<=start:
            return
        # Only reuse an exact selection. A larger phrase must stay untouched.
        event=next((e for e in self.events if e.word_ids==ids),None)
        if event is None:
            category='Filler phrases' if len(words)>1 else 'Context-dependent words'
            event=Event(self.audio['id'],category,start,end,
                score=words[0].get('confidence') if len(words)==1 else None,
                model='manual',model_version='1',method='manual',
                stage='fillers',text=' '.join(w['text'] for w in words),word_ids=ids)
            self.events.append(event)
        elif len(words)>1:
            event.start,event.end=start,end
        event.action='Remove'
        event.enabled=True
        event.review_status='approved'
        event.requires_review=False
        event.manually_modified=True
        self.persist()
        self.select_id(event.id)

    def clear_word_selection(self):
        self.word_anchor=None
        self.selected_words=[]
        self.wave.selection_range=None
        self.wave.update()

    def select_word(self,words,index):
        if self.word_anchor is None or not QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier:
            self.word_anchor=index
        first,last=sorted((self.word_anchor,index))
        self.selected_words=words[first:last+1]
        start,end=words[first]['start'],words[last]['end']
        self.wave.selection_range=(start,end)
        # Don't leave an unrelated row active for review or deletion.
        with QSignalBlocker(self.table):
            self.table.setCurrentCell(-1,-1)
        self.wave.current=''
        if first==last:
            super().select_word(words,index)
        else:
            wave=self.wave
            if wave.duration and not (wave.offset<=start and end<=wave.offset+wave.span):
                wave.span=min(wave.duration,max(wave.span,(end-start)*1.2))
                wave.offset=max(0,min(wave.duration-wave.span,(start+end-wave.span)/2))
            self.seek_word(start)
        self.highlight_selected_word(scroll=False)

    def table_selected(self):
        super().table_selected()
        if hasattr(self,'transcript_view'):
            self.clear_word_selection()
            self.highlight_selected_word()

    def highlight_selected_word(self,scroll=True):
        view=self.transcript_view
        view.setExtraSelections([])
        event=self.selected_event()
        if self.selected_words:
            ids=[self.selected_words[0]['id'],self.selected_words[-1]['id']]
        elif event and self.table.selectionModel().hasSelection():
            ids=event.word_ids
        else:
            return
        if ids:
            first=self.word_ranges.get(ids[0])
            last=self.word_ranges.get(ids[-1])
            if not first or not last:
                return
            cursor=QTextCursor(view.document())
            cursor.setPosition(first[0])
            cursor.setPosition(last[1],QTextCursor.MoveMode.KeepAnchor)
        else:
            # Manually added entries have no transcript word IDs.
            cursor=view.document().find(event.text)
            if cursor.isNull():
                return
        selection=QTextEdit.ExtraSelection()
        selection.cursor=cursor
        selection.format.setBackground(QColor('#155bb5'))
        selection.format.setForeground(QColor('#ffffff'))
        view.setExtraSelections([selection])
        if scroll:
            cursor.clearSelection()
            view.setTextCursor(cursor)
            view.ensureCursorVisible()

    def find_word(self):
        if not self.transcript_view.find(self.transcript_search.text()):
            self.transcript_view.moveCursor(QTextCursor.MoveOperation.Start);self.transcript_view.find(self.transcript_search.text())

    def item_changed(self,item):
        if item.column()==0:
            for e in self.events:
                if e.id==item.data(Qt.ItemDataRole.UserRole):
                    e.enabled=item.checkState()==Qt.CheckState.Checked
                    e.review_status='approved' if e.enabled else 'rejected'
                    e.requires_review=False;e.manually_modified=True
            self.persist()

    def select_all(self,enabled):
        for e in self.events:
            e.enabled=enabled;e.manually_modified=True
            e.review_status='pending' if enabled else 'rejected'
            e.requires_review=enabled
        self.persist()

    def review(self,approve):
        e=self.selected_event()
        if e:
            e.enabled=approve;e.review_status='approved' if approve else 'rejected';e.requires_review=False;e.manually_modified=True;self.persist()

    def add(self):
        if not self.audio:return
        text,ok=QInputDialog.getText(self,'Manual filler detection','Word or phrase')
        if ok and text.strip():
            start=min(self.player.position()/1000,max(0,self.audio['duration']-.1))
            e=Event(self.audio['id'],'Vocal fillers',start,min(self.audio['duration'],start+.2),model='manual',model_version='1',method='manual',stage='fillers',text=text.strip(),manually_modified=True)
            self.edit_event(e,True)

    def edit_event(self,event,new=False):
        super().edit_event(event,new)
        event.stage='fillers'
        if event.manually_modified:
            event.review_status='pending';event.requires_review=True
            if event in self.events:self.persist()

    def play(self):
        if self.audio and self.player.source()!=QUrl.fromLocalFile(self.audio['path']):
            self.player.setSource(QUrl.fromLocalFile(self.audio['path']))
        super().play()

    def play_event(self,context):
        if self.audio and self.player.source()!=QUrl.fromLocalFile(self.audio['path']):
            self.player.setSource(QUrl.fromLocalFile(self.audio['path']))
        super().play_event(context)

    def preview(self,action):
        event=self.selected_event()
        if not event or not self.audio or not self.source_unchanged():return
        self.stop()
        self.preview_path=self.pipeline.path.parent/'filler-preview.wav'
        request=self.pipeline.path.parent/'filler-preview.json'
        atomic_json(request,dict(source=self.audio,event={**asdict(event),'action':action}))
        self.start_worker('preview',[request,self.preview_path])
