"""Versioned, non-destructive pipeline and edit decisions (stdlib only)."""
from dataclasses import dataclass, asdict, field
from pathlib import Path
import hashlib
import json
import math
import os
import subprocess
import uuid

STAGES = ('noise', 'unwanted', 'fillers', 'pauses', 'editing', 'leveling', 'export')
CATEGORIES = {'Coughing': 42, 'Sniffing': 45, 'Sneezing': 44, 'Throat clearing': 43,
              'Breathing': 36, 'Gasping': 39, 'Panting': 40, 'Wheezing': 37,
              'Snorting': 41, 'Burping': 53, 'Grunting': 34, 'Groaning': 33}
ACTIONS = ('Remove', 'Silence', 'Reduce Volume', 'Keep', 'Shorten Pause')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def audio_metadata(path):
    data = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
        '-show_entries', 'stream=sample_rate,channels,duration:format=duration', '-of', 'json', str(path)]))
    if not data['streams']:
        raise ValueError('No audio stream found.')
    stream = data['streams'][0]
    return {'duration': float(stream.get('duration', data['format'].get('duration', 0))),
            'sample_rate': int(stream['sample_rate']), 'channels': int(stream['channels'])}


def audio_info(path):
    path = Path(path).resolve(strict=True)
    return {**audio_metadata(path), 'id': fingerprint(path), 'path': str(path),
            'stat': [path.stat().st_size, path.stat().st_mtime_ns, path.stat().st_ino]}


@dataclass
class Event:
    source_id: str
    category: str
    start: float
    end: float
    score: float | None = None
    model: str = 'YAMNet'
    model_version: str = 'audioset-tflite-1'
    method: str = 'overlapping-classification+energy'
    action: str = 'Keep'
    gain_db: float = -12.0
    enabled: bool = False
    manually_modified: bool = False
    speech_overlap: bool = False
    requires_review: bool = True
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    stage: str = 'unwanted'
    text: str = ''
    word_ids: list[str] = field(default_factory=list)
    review_status: str = 'pending'
    conflicts: list[str] = field(default_factory=list)

    original_duration: float | None = None
    target_duration: float | None = None
    removal_intervals: list = field(default_factory=list)
    estimated_savings: float = 0.0
    boundary_info: dict = field(default_factory=dict)
    dependencies: list[str] = field(default_factory=list)

    def validate(self, source):
        if self.source_id != source['id']:
            raise ValueError('Decisions belong to different audio content.')
        if not all(math.isfinite(v) for v in (self.start, self.end, self.gain_db)):
            raise ValueError('Non-finite event value.')
        if not 0 <= self.start < self.end <= source['duration'] + 1e-6:
            raise ValueError('Event boundaries are outside the input timeline.')
        if self.score is not None and (not math.isfinite(self.score) or not 0 <= self.score <= 1):
            raise ValueError('Invalid detection score.')
        if self.action not in ACTIONS or not -96 <= self.gain_db <= 0:
            raise ValueError('Invalid action or gain reduction.')
        if not self.id or not self.category:
            raise ValueError('Event identifier and category are required.')
        if not isinstance(self.text, str) or not isinstance(self.word_ids, list) or any(not isinstance(w, str) for w in self.word_ids):
            raise ValueError('Invalid event text or transcript word identifiers.')
        if self.stage not in ('unwanted', 'fillers', 'pauses') or self.review_status not in ('pending', 'approved', 'rejected'):
            raise ValueError('Invalid event stage or review status.')
        if self.stage == 'pauses':
            if not isinstance(self.boundary_info, dict) or not isinstance(self.dependencies, list) or any(not isinstance(i,str) for i in self.dependencies):
                raise ValueError('Invalid pause boundary metadata or dependencies.')
            if self.original_duration is not None and (not math.isfinite(self.original_duration) or abs(self.original_duration-(self.end-self.start))>1e-6):
                raise ValueError('Invalid original pause duration.')
            if self.target_duration is None or not math.isfinite(self.target_duration) or not 0 <= self.target_duration <= self.end-self.start+1e-6:
                raise ValueError('Invalid retained pause duration.')
            if not math.isfinite(self.estimated_savings) or self.estimated_savings < 0:
                raise ValueError('Invalid pause savings.')
            for a,b in self.removal_intervals:
                if not all(math.isfinite(v) for v in (a,b)) or not self.start <= a < b <= self.end:
                    raise ValueError('Invalid pause removal interval.')
        for key in ('enabled', 'manually_modified', 'speech_overlap', 'requires_review'):
            if type(getattr(self, key)) is not bool:
                raise ValueError('Invalid event flags.')


class Pipeline:
    def __init__(self, path, *, load=True):
        self.path = Path(path).resolve()
        self.data = {'version': 1, 'original': None, 'stages': {}, 'settings': {}, 'events': [], 'originals': []}
        if load and self.path.exists():
            data = json.loads(self.path.read_text())
            if data.get('version') not in (1, 2):
                raise ValueError('Unsupported pipeline version.')
            self.data.update(data)
            self.data.pop('history', None)  # Discard legacy processed-file history.
            for stage in self.data['stages'].values():
                if stage.get('status') in ('processing', 'analyzing'):
                    stage['status'] = 'interrupted'

            for stage in self.data.get('automation', {}).get('stages', {}).values():
                if stage.get('status') == 'Running':
                    try:
                        owner=stage.get('owner_pid')
                        if not owner:raise ProcessLookupError
                        os.kill(owner,0)
                    except ProcessLookupError:stage.update(status='Cancelled', error='Application interrupted; resume to retry this stage')
                    except PermissionError:pass

    def save(self):
        self.data['version'] = 2
        atomic_json(self.path, self.data)

    @property
    def active(self):
        return self.data['stages'].get('noise', {}).get('audio')

    def invalidate(self, stage):
        leveled = self.data['stages'].get('leveling', {}).get('output')
        if leveled:
            self.data.setdefault('leveling_history', []).append(leveled)
        self.data.pop('leveling_analysis', None)
        previous = self.data['stages'].get('editing', {}).get('output')
        if previous:
            self.data.setdefault('editing_history', []).append(previous)
        for downstream in STAGES[STAGES.index(stage):]:
            self.data['stages'].pop(downstream, None)
        self.data.pop('editing_plan', None)
        self.data.pop('editing_signature', None)
        self.data['events'] = []
        self.data.pop('transcript', None)
        self.data['filler_events'] = []
        self.data['pause_events'] = []
        self.data.pop('vad', None)

    def original(self, audio):
        if audio not in self.data['originals']:
            self.data['originals'].append(audio)
        if self.data['original'] != audio:
            self.invalidate('noise')
            self.data['original'] = audio
        self.save()

    def denoised(self, audio):
        self.invalidate('noise')
        self.data['stages']['noise'] = {'audio': audio, 'status': 'complete'}
        self.save()

    def event_key(self, stage):
        if stage not in ('unwanted', 'fillers', 'pauses'):
            raise ValueError('Invalid detection stage.')
        return {'unwanted':'events', 'fillers':'filler_events', 'pauses':'pause_events'}[stage]

    def set_events(self, events, source_id, stage='unwanted'):
        key = self.event_key(stage)
        if not self.active or source_id != self.active['id']:
            raise ValueError('Input changed during detection.')
        ids = set()
        for event in events:
            event.stage = stage
            event.validate(self.active)
            if event.id in ids:
                raise ValueError('Duplicate event identifier.')
            ids.add(event.id)
        if stage != 'pauses' and self.data.get(key, []) != [asdict(e) for e in events]:
            old = {e['id']:e for e in self.data.get(key, [])}
            new = {e.id:asdict(e) for e in events}
            changed = [e for identifier in old.keys() | new.keys() if old.get(identifier) != new.get(identifier) for e in (old.get(identifier),new.get(identifier)) if e]
            self.invalidate_pauses([[e['start'],e['end']] for e in changed])
        self.invalidate_editing()
        other_key = self.event_key('fillers' if stage == 'unwanted' else 'unwanted')
        other = self.data.get(other_key, [])
        for event in (events if stage != 'pauses' else []):
            event.conflicts = [e['id'] for e in other if event.start < e['end'] and e['start'] < event.end]
        self.data[key] = [asdict(e) for e in events]
        for e in (other if stage != 'pauses' else []):
            e['conflicts'] = [event.id for event in events if event.start < e['end'] and e['start'] < event.end]
        self.data['stages'].setdefault(stage, {}).update(status='review', source_id=source_id)
        self.save()

    def export_events(self, path, stage='unwanted'):
        self.event_key(stage)
        target = Path(path)
        protected = self.data['originals']
        if self.active:
            protected = protected + [self.active]
        for audio in protected:
            source = Path(audio['path'])
            if target.resolve() == source.resolve() or (target.exists() and source.exists() and target.samefile(source)):
                raise ValueError('Decision export must not overwrite audio.')
        atomic_json(path, {'version': 2, 'stage': stage, 'source': self.active, 'events': self.data.get(self.event_key(stage), [])})

    def import_events(self, path, stage='unwanted'):
        data = json.loads(Path(path).read_text())
        if data.get('version') not in (1, 2) or not self.active or data['source']['id'] != self.active['id']:
            raise ValueError('Unsupported version or different source audio.')
        if data.get('stage', 'unwanted') != stage:
            raise ValueError('Decisions belong to a different stage.')
        self.set_events([Event(**e) for e in data['events']], self.active['id'], stage)

    def set_transcript(self, transcript):
        from .transcription import validate_transcript
        validate_transcript(transcript, self.active)
        self.invalidate_pauses()
        self.data['transcript'] = transcript
        self.data['filler_events'] = []
        for event in self.data['events']:
            event['conflicts'] = []
        self.data['stages']['fillers'] = {'status': 'transcribed', 'source_id': self.active['id']}
        self.save()

    def clear_transcript(self):
        self.invalidate_pauses()
        for event in self.data['events']:
            event['conflicts'] = []
        self.data.pop('transcript', None)
        self.data['filler_events'] = []
        self.data['stages'].pop('fillers', None)
        self.save()

    @property
    def leveling_input(self):
        stage = self.data['stages'].get('editing', {})
        return stage.get('output') if stage.get('status') == 'complete' else None

    def invalidate_editing(self):
        stage = self.data['stages'].get('editing')
        if stage:
            stage['status'] = 'stale'
        self.invalidate_leveling()

    def invalidate_pauses(self, changed_intervals=None):
        self.invalidate_editing()
        # Retain cache and manual work, but require rule evaluation against new evidence.
        self.data['stages'].setdefault('pauses', {})['status'] = 'stale'
        for e in self.data.get('pause_events', []):
            if changed_intervals is not None and not any(a <= e['end']+.5 and e['start']-.5 <= b for a,b in changed_intervals):
                continue
            e['boundary_info'].setdefault('previous_enabled', e['enabled'])
            e['enabled'] = False
            e['requires_review'] = True
            e['boundary_info']['stale'] = True

    def invalidate_leveling(self):
        export = self.data['stages'].get('export')
        if export:export['status'] = 'stale'
        stage = self.data['stages'].get('leveling')
        if stage:
            stage['status'] = 'stale'
        self.data.pop('leveling_analysis', None)

    @property
    def export_input(self):
        stage = self.data['stages'].get('leveling', {})
        source = self.leveling_input
        output = stage.get('output')
        return output if source and stage.get('status') == 'complete' and output and output['source_id'] == source['id'] and output['settings'] == self.data.get('leveling_settings', output['settings']) else None
