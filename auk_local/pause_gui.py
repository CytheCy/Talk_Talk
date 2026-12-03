"""Stage 4 review using the existing transport, waveform and worker lifecycle."""
from dataclasses import asdict
import json
from pathlib import Path
from PySide6.QtCore import Qt, QUrl, QTimer
from PySide6.QtWidgets import (QHBoxLayout,QGridLayout,QGroupBox,QLabel,QCheckBox,QComboBox,
    QTableWidgetItem,QPushButton,QInputDialog,QDialog,QFormLayout,QDialogButtonBox,QTextBrowser)
from auk_local.notifications import ring_bell
from .unwanted_gui import UnwantedTab, button, spin
from .pipeline import Event,atomic_json
from .pauses import PauseSettings,CATEGORIES,presets,detect,summary,propose,dependencies_signature

class PauseTab(UnwantedTab):
    stage='pauses';events_key='pause_events';settings_key='pause_settings'
    categories=CATEGORIES;runtime='.venv-pauses';worker_module='auk_local.pause_worker';setup_script='scripts/setup_pauses.sh'

    def __init__(self,pipeline,parent=None):
        super().__init__(pipeline,parent)
        self.detection_group.hide()
        for b in self.findChildren(QPushButton):
            if b.text()=='Reopen Processed Audio…':b.hide()
            if b.text()=='Add Manual Detection':b.setText('Add Manual Pause')
        self.detect_button.setText('Detect Pauses');self.cancel_button.setText('Cancel Analysis');self.clear_button.setText('Clear Pause Results')
        self.table.setColumnCount(11)
        self.table.setHorizontalHeaderLabels(['Include','Pause Type','Start','End','Original Duration','Target Duration','Time Saved','Speech Boundary Status','Review Status','Action','Dependencies'])
        self.table.setSelectionMode(self.table.SelectionMode.ExtendedSelection)
        self.range_field.clear();self.range_field.addItems(['Start (s)','Duration (s)','Time saved (s)'])
        group=QGroupBox('Pause settings · all timestamps reference unchanged denoised audio');grid=QGridLayout(group)
        self.preset=QComboBox();self.preset.addItems([*presets(),*pipeline.data.get('pause_presets',{}),'Custom'])
        self.preset.setCurrentText(pipeline.data.get('pause_preset','Standard'))
        grid.addWidget(self.preset,0,0);save=QPushButton('Save Preset');save.clicked.connect(self.save_preset);grid.addWidget(save,0,1)
        self.limits={};self.kinds={}
        settings=PauseSettings(**pipeline.data.get(self.settings_key,{}))
        for i,c in enumerate(CATEGORIES):
            w=spin(settings.maximums[c],0,120);check=QCheckBox(c);check.setChecked(c in settings.categories)
            self.limits[c]=w;self.kinds[c]=check
            grid.addWidget(check,1+i//4,(i%4)*2);grid.addWidget(w,1+i//4,(i%4)*2+1)
        self.options={}
        for i,(key,label,high) in enumerate([('minimum_duration','Minimum detectable (s)',30),('minimum_retained','Minimum retained (s)',30),('minimum_savings','Minimum savings (s)',30),('threshold','VAD speech threshold (lower = sensitive)',.95),('padding','Boundary padding (s)',2),('energy_limit','Non-speech energy review threshold',1)]):
            w=spin(getattr(settings,key),.05 if key=='threshold' else 0,high);self.options[key]=w
            grid.addWidget(QLabel(label),3+i//3,(i%3)*2);grid.addWidget(w,3+i//3,(i%3)*2+1)
        self.flags={}
        for i,(key,label) in enumerate([('protect_speech','Speech boundary protection'),('auto_select','Auto-select reliable pauses'),('require_review','Require manual review for ambiguous regions')]):
            w=QCheckBox(label);w.setChecked(getattr(settings,key));self.flags[key]=w;grid.addWidget(w,5,i*2,1,2)
        # Speech evidence always protects the actual cut even when contextual protection is disabled.
        self.flags['protect_speech'].setToolTip('Speech is always excluded from cuts; disabling this requires manual review of every proposal.')
        self.layout().insertWidget(4,group)
        row=QHBoxLayout();self.analyze_button=button(row,'Analyze Speech Activity',self.analyze)
        button(row,'Recalculate Proposed Reductions',self.detect);button(row,'Reset Settings',lambda:self.set_settings(presets()['Standard'],'Standard'))
        self.overlays=QCheckBox('Show approved upstream decisions');self.overlays.setChecked(True)
        self.overlays.toggled.connect(self.refresh);row.addWidget(self.overlays)
        self.layout().insertLayout(5,row)
        self.context=QLabel();self.context.setWordWrap(True);self.layout().insertWidget(6,self.context)
        self.transcript_view=QTextBrowser();self.transcript_view.setOpenLinks(False);self.transcript_view.anchorClicked.connect(self.word_clicked);self.transcript_view.setMaximumHeight(90);self.layout().addWidget(self.transcript_view)
        row=QHBoxLayout()
        button(row,'Preview Original With Context',lambda:self.preview(False));button(row,'Preview Reduction',lambda:self.preview(True))
        button(row,'Approve',lambda:self.review(True));button(row,'Reject',lambda:self.review(False));button(row,'Restore Original Duration',self.restore)
        self.layout().addLayout(row)
        self.stats=QLabel();self.stats.setWordWrap(True);self.layout().addWidget(self.stats)
        self.preset.currentTextChanged.connect(self.choose_preset)
        for w in [*self.limits.values(),*self.options.values()]:w.valueChanged.connect(self.save_settings)
        for w in [*self.kinds.values(),*self.flags.values()]:w.toggled.connect(self.save_settings)
        self.wave.boundaryAdjusted.connect(self.wave_adjusted)
        self.signature=None
        self.dependency_timer=QTimer(self,interval=600);self.dependency_timer.timeout.connect(self.dependencies_changed);self.dependency_timer.start()
        self.refresh()

    def upstream(self):return self.pipeline.data.get('events',[])+self.pipeline.data.get('filler_events',[])
    def settings_data(self):
        if not hasattr(self,'flags'):return self.pipeline.data.get(self.settings_key,{})
        return dict(maximums={c:w.value() for c,w in self.limits.items()},categories=[c for c,w in self.kinds.items() if w.isChecked()],
            **{k:w.value() for k,w in self.options.items()},**{k:w.isChecked() for k,w in self.flags.items()})
    def save_settings(self,*_):
        if not hasattr(self,'flags'):return
        self.pipeline.data[self.settings_key]=self.settings_data();self.pipeline.data['pause_preset']='Custom';self.pipeline.save()
        self.preset.blockSignals(True);self.preset.setCurrentText('Custom');self.preset.blockSignals(False)
        if self.pipeline.data.get('vad'):self.detect()
    def set_settings(self,data,name):
        for c,w in self.limits.items():w.blockSignals(True);w.setValue(data['maximums'][c]);w.blockSignals(False)
        for c,w in self.kinds.items():w.blockSignals(True);w.setChecked(c in data['categories']);w.blockSignals(False)
        for k,w in self.options.items():w.blockSignals(True);w.setValue(data[k]);w.blockSignals(False)
        for k,w in self.flags.items():w.blockSignals(True);w.setChecked(data[k]);w.blockSignals(False)
        self.pipeline.data[self.settings_key]=self.settings_data();self.pipeline.data['pause_preset']=name;self.pipeline.save()
        self.preset.blockSignals(True);self.preset.setCurrentText(name);self.preset.blockSignals(False)
        if self.pipeline.data.get('vad'):self.detect()
    def choose_preset(self,name):
        data={**presets(),**self.pipeline.data.get('pause_presets',{})}.get(name)
        if data:self.set_settings(data,name)
    def save_preset(self):
        name,ok=QInputDialog.getText(self,'Save pause preset','Preset name')
        if ok and name.strip() and name not in (*presets(),'Custom'):
            self.pipeline.data.setdefault('pause_presets',{})[name]=self.settings_data();self.pipeline.save()
            if self.preset.findText(name)<0:self.preset.addItem(name)
            self.preset.setCurrentText(name)
    def load(self,path,kind='restore'):
        if not self.pipeline.active or str(Path(path).resolve())!=self.pipeline.active['path']:return
        self.audio=self.pipeline.active;self.events=[Event(**e) for e in self.pipeline.data.get(self.events_key,[])];super().load(path,'restore')
    def invalidate(self):
        if self.busy():self.cancel();self.worker.waitForFinished(3000)
        self.stop();self.audio=None;self.events=[];self.wave.peaks=[];self.wave.duration=0;self.refresh()
    def analyze(self):
        if self.busy() or not self.audio or not self.source_unchanged():return
        vad=self.pipeline.data.get('vad')
        if vad and vad['source_id']==self.audio['id']:
            self.status.setText('Using cached Silero speech activity. Detect Pauses evaluates current rules.');return
        self.pipeline.data['stages'].setdefault('pauses',{}).update(status='analyzing',source_id=self.audio['id']);self.pipeline.save()
        self.launch('analyze',self.audio['path'])
    def worker_done(self,code,status):
        if not self.job or self.job[0] not in ('analyze','preview','rules'):super().worker_done(code,status);return
        self.read_worker();self.started=None
        for w in (self.detect_button,self.install_button,self.clear_button):w.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if self.cancelled or code:
            self.pipeline.data['stages'].setdefault('pauses',{})['status']='cancelled' if self.cancelled else 'failed';self.pipeline.save()
            self.status.setText('Cancelled; previous results retained.' if self.cancelled else 'Failed: '+(self.error or bytes(self.worker.readAllStandardError()).decode(errors='replace')[-1200:]));return
        if not self.audio or not self.source_unchanged():return
        try:
            if self.job[0]=='analyze':
                vad=json.loads(self.result_path.read_text())
                if vad['source_id']!=self.audio['id']:raise ValueError('Stale VAD discarded')
                self.pipeline.data['vad']=vad;self.pipeline.data['stages'].setdefault('pauses',{})['status']='speech analyzed';self.pipeline.save();self.progress.setValue(100);self.refresh()
            elif self.job[0]=='rules':
                data=json.loads(self.result_path.read_text())
                if self.settings_data()!=self.job_settings or data['source_id']!=self.audio['id'] or self.revision!=self.job_revision or data['signature']!=dependencies_signature(self.pipeline.data.get('transcript'),self.upstream()):
                    raise ValueError('Evidence or manual decisions changed; stale proposals discarded. Recalculate to retry.')
                self.events=[Event(**e) for e in data['events']];self.signature=data['signature'];self.persist()
            else:self.player.setSource(QUrl.fromLocalFile(str(self.preview_path)));self.player.play()
            if self.job[0]=='analyze':ring_bell()
        except (OSError,ValueError,KeyError) as exc:self.status.setText(str(exc))
    def detect(self):
        if not self.audio or not self.source_unchanged():return
        vad=self.pipeline.data.get('vad')
        if not vad:self.status.setText('Analyze Speech Activity first. Transcription is optional.');return
        if self.audio['duration']>300:
            if self.busy():
                self.rules_pending=True;return
            request=self.pipeline.path.parent/'pause-rule-request.json'
            atomic_json(request,dict(vad=vad,source=self.audio,settings=self.settings_data(),transcript=self.pipeline.data.get('transcript'),upstream=self.upstream(),previous=[asdict(e) for e in self.events],signature=dependencies_signature(self.pipeline.data.get('transcript'),self.upstream())))
            self.job_settings=self.settings_data();self.launch('rules',request);return
        try:
            self.events=detect(vad,self.audio,PauseSettings(**self.settings_data()),self.pipeline.data.get('transcript'),self.upstream(),self.events)
            self.signature=dependencies_signature(self.pipeline.data.get('transcript'),self.upstream());self.persist()
            self.status.setText('Pause rules evaluated from cached speech activity. Review ambiguous regions before shortening.')
        except (ValueError,TypeError,KeyError) as exc:self.status.setText(str(exc))
    def dependencies_changed(self):
        if not self.audio:return
        if getattr(self,'rules_pending',False) and not self.busy():
            self.rules_pending=False;self.detect()
        signature=dependencies_signature(self.pipeline.data.get('transcript'),self.upstream())
        if self.signature is None:self.signature=signature
        elif signature!=self.signature:
            self.signature=signature
            self.events=[Event(**e) for e in self.pipeline.data.get(self.events_key,[])]
            if self.pipeline.data.get('vad'):
                if self.busy():self.rules_pending=True
                else:self.detect()
    def refresh(self):
        if not hasattr(self,'stats'):return
        identifier=self.selected_event().id if self.selected_event() else None
        self.table.blockSignals(True);self.table.setSortingEnabled(False);self.table.setRowCount(len(self.events))
        for r,e in enumerate(self.events):
            values=['',e.category,e.start,e.end,e.end-e.start,e.target_duration,e.estimated_savings,e.boundary_info.get('status','Review'),e.review_status+(' · Review' if e.requires_review else '')+(' · Conflict' if e.conflicts else ''),e.action,','.join(e.dependencies)]
            for c,v in enumerate(values):
                item=QTableWidgetItem();item.setData(Qt.ItemDataRole.DisplayRole,round(v,3) if isinstance(v,float) else v);item.setData(Qt.ItemDataRole.UserRole,e.id)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if c==0:item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable);item.setCheckState(Qt.CheckState.Checked if e.enabled else Qt.CheckState.Unchecked)
                self.table.setItem(r,c,item)
        self.table.setSortingEnabled(True);self.table.blockSignals(False);self.wave.events=self.events
        from .pauses import speech_intervals
        vad=self.pipeline.data.get('vad')
        self.wave.speech=speech_intervals(vad,self.options['threshold'].value()) if vad else []
        self.wave.upstream=self.upstream() if self.overlays.isChecked() else []
        self.wave.update();self.filter_rows()
        if identifier:self.select_id(identifier)
        transcript=self.pipeline.data.get('transcript')
        import html
        if transcript:
            self.transcript_view.setHtml(' '.join(f'<a href="word:{w["id"]}">{html.escape(w["text"])}</a>' for w in transcript.get('words',[])))
        else:self.transcript_view.setPlainText('No transcript: contextual classification and boundary protection are less reliable.')
        self.context.setText(f"Transcript: {'available' if transcript else 'unavailable'} · VAD: {'cached' if vad else 'not analyzed'} · Silero 6.2 ONNX CPU · Preset: {self.pipeline.data.get('pause_preset','Standard')}")
        if self.audio:
            stats=summary(self.audio,self.events,self.upstream());self.stats.setText('Estimates · '+ ' · '.join(f'{k.replace("_"," ")}: {v:.3f}' if isinstance(v,float) else f'{k.replace("_"," ")}: {v}' for k,v in stats.items()))
        self.count.setText(f'{len(self.events)} pauses · {sum(e.enabled for e in self.events)} selected')
    def filter_rows(self,*_):
        if self.table.columnCount()!=11:return
        for r in range(self.table.rowCount()):
            e=self.table.item(r,1)
            if not e:continue
            value=self.table.item(r,[2,4,6][self.range_field.currentIndex()]).data(Qt.ItemDataRole.DisplayRole)
            self.table.setRowHidden(r,not self.range_min.value()<=value<=self.range_max.value() or self.filter_category.currentIndex()>0 and e.text()!=self.filter_category.currentText() or self.filter_text.text().casefold() not in ' '.join(self.table.item(r,c).text() for c in range(1,11)).casefold())
    def item_changed(self,item):
        if item.column()==0:
            for e in self.events:
                if e.id==item.data(Qt.ItemDataRole.UserRole):e.enabled=item.checkState()==Qt.CheckState.Checked;e.manually_modified=True;e.review_status='approved' if e.enabled else 'rejected';e.requires_review=False
            self.persist()
    def review(self,approve):
        for e in self.selected_events():e.enabled=approve;e.review_status='approved' if approve else 'rejected';e.requires_review=False;e.manually_modified=True
        self.persist()
    def selected_events(self):
        ids={self.table.item(i.row(),0).data(Qt.ItemDataRole.UserRole) for i in self.table.selectionModel().selectedRows()}
        return [e for e in self.events if e.id in ids]
    def select_all(self,enabled):
        for e in self.events:e.enabled=enabled;e.manually_modified=True;e.review_status='approved' if enabled else 'rejected';e.requires_review=False
        self.persist()
    def add(self):
        if not self.audio:return
        a=min(self.player.position()/1000,max(0,self.audio['duration']-.1))
        self.edit_event(Event(self.audio['id'],CATEGORIES[-1],a,min(self.audio['duration'],a+1),stage='pauses',target_duration=.5,action='Shorten Pause',method='manual',manually_modified=True),True)
    def edit_event(self,event,new=False):
        dialog=QDialog(self);dialog.setWindowTitle('Pause · source timeline');form=QFormLayout(dialog)
        category=QComboBox();category.addItems(CATEGORIES);category.setCurrentText(event.category)
        start=spin(event.start,0,self.audio['duration']);end=spin(event.end,0,self.audio['duration']);target=spin(event.target_duration or 0,0,self.audio['duration'])
        for label,w in [('Pause type',category),('Source start (s)',start),('Source end (s)',end),('Target retained duration (s)',target)]:form.addRow(label,w)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);form.addRow(buttons)
        if dialog.exec()==QDialog.DialogCode.Accepted:
            if end.value()<=start.value() or target.value()>end.value()-start.value():self.status.setText('Invalid boundaries or retained duration');return
            event.start=start.value();event.end=end.value();event.category=category.currentText();event.target_duration=target.value();event.action='Shorten Pause';event.manually_modified=True;event.enabled=False;event.requires_review=True
            propose(event,PauseSettings(**self.settings_data()),self.upstream())
            if new:self.events.append(event)
            # Re-evaluate manual boundaries against protected speech before approval.
            if self.pipeline.data.get('vad'):self.detect()
            else:self.persist()
    def restore(self):
        for e in self.selected_events():e.target_duration=e.end-e.start;e.removal_intervals=[];e.estimated_savings=0;e.action='Keep';e.enabled=False;e.manually_modified=True
        self.persist()
    def preview(self,shortened):
        events=self.selected_events()
        if not events or not self.audio or not self.source_unchanged() or self.busy():return
        from .pauses import union,approved
        begin=max(0,min(e.start for e in events)-1.5);end=min(self.audio['duration'],max(e.end for e in events)+1.5)
        cuts=union([i for e in events for i in e.removal_intervals]+[[max(begin,e['start']),min(end,e['end'])] for e in approved(self.upstream()) if begin<e['end'] and e['start']<end]) if shortened else []
        self.preview_mapping=(begin,cuts)
        self.stop();self.preview_path=self.pipeline.path.parent/'pause-preview.wav';request=self.pipeline.path.parent/'pause-preview.json'
        atomic_json(request,dict(source=self.audio,events=[asdict(e) for e in events],shortened=shortened,upstream=self.upstream(),output=str(self.preview_path)))
        self.launch('preview',request)
    def play(self):
        if self.audio and self.player.source()!=QUrl.fromLocalFile(self.audio['path']):self.player.setSource(QUrl.fromLocalFile(self.audio['path']))
        super().play()
    def play_event(self,context):
        if self.audio:self.player.setSource(QUrl.fromLocalFile(self.audio['path']))
        super().play_event(context)

    def word_clicked(self,url):
        wid=url.toString().split(':',1)[-1]
        word=next((w for w in self.pipeline.data.get('transcript',{}).get('words',[]) if w['id']==wid),None)
        if word:
            self.player.setSource(QUrl.fromLocalFile(self.audio['path']));self.seek(word['start'])
            nearby=[e for e in self.events if abs(e.start-word['end'])<.5 or abs(e.end-word['start'])<.5]
            if nearby:self.select_id(nearby[0].id)

    def table_selected(self):
        super().table_selected()
        e=self.selected_event()
        if e and hasattr(self,'transcript_view'):
            words=self.pipeline.data.get('transcript',{}).get('words',[])
            nearby=[w for w in words if w['end']<=e.start]
            if nearby:
                from PySide6.QtGui import QTextCursor
                self.transcript_view.moveCursor(QTextCursor.MoveOperation.Start)
                self.transcript_view.find(nearby[-1]['text'])

    def import_json(self):
        super().import_json()
        if self.pipeline.data.get('vad'):self.detect()
        else:
            for e in self.events:e.enabled=False;e.requires_review=True
            self.persist()

    def cancel(self):
        self.rules_pending=False
        super().cancel()

    def position_changed(self,ms):
        preview=getattr(self,'preview_path',None)
        if preview and self.player.source()==QUrl.fromLocalFile(str(preview)) and hasattr(self,'preview_mapping'):
            begin,cuts=self.preview_mapping;t=begin+ms/1000
            for a,b in cuts:
                if t>=a:t+=b-a
                else:break
            super().position_changed(round(t*1000))
            self.clock.setText('Preview · source '+self.clock.text())
        else:super().position_changed(ms)

    def seek(self,seconds):
        if self.audio and self.player.source()!=QUrl.fromLocalFile(self.audio['path']):
            self.player.setSource(QUrl.fromLocalFile(self.audio['path']))
        super().seek(seconds)

    def wave_adjusted(self,identifier,start,end):
        event=next((e for e in self.events if e.id==identifier),None)
        if not event:return
        event.start=start;event.end=end;event.original_duration=end-start
        event.target_duration=min(event.target_duration,end-start)
        event.manually_modified=True;event.enabled=False;event.requires_review=True;event.review_status='pending'
        if self.pipeline.data.get('vad'):self.detect()
        else:
            event.removal_intervals=[];event.estimated_savings=0
            self.persist()
