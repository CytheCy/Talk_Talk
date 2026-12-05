"""Sentence timing on the leveled output and shared camera/export instructions."""
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path

from .pipeline import fingerprint
from .stills import source_key, transcript_text, still_sentences

MOVEMENTS = ('Zoom in', 'Zoom out', 'Pan left', 'Pan right', 'Pan up', 'Pan down',
             'Pan up left', 'Pan down right', 'Static hold')


@dataclass
class RenderSettings:
    width: int = 1920
    height: int = 1080
    frame_rate: int = 30
    background_color: str = 'black'


@dataclass
class CameraFrame:
    kind: str = 'Static'
    start_x: float = .5
    start_y: float = .5
    end_x: float = .5
    end_y: float = .5
    start_zoom: float = 1
    end_zoom: float = 1


def camera_for(movement):
    if movement not in MOVEMENTS:
        raise ValueError('Unknown camera movement')
    camera = CameraFrame(kind=movement)
    if movement == 'Static hold':
        camera.kind = 'Static'
    elif movement == 'Zoom in':
        camera.end_zoom = 1.18
    elif movement == 'Zoom out':
        camera.start_zoom = 1.18
    else:
        camera.start_zoom = camera.end_zoom = 1.18
        dx = -1 if 'left' in movement else 1 if 'right' in movement else 0
        dy = -1 if 'up' in movement else 1 if 'down' in movement else 0
        camera.start_x, camera.end_x = .5 - dx * .5, .5 + dx * .5
        camera.start_y, camera.end_y = .5 - dy * .5, .5 + dy * .5
    return camera


@dataclass
class PlannedSegment:
    source_path: str
    source_fingerprint: str
    start_frame: int
    end_frame: int
    width: int
    height: int
    camera: CameraFrame
    sentence_id: int
    text: str
    movement: str
    asset_kind: str = 'still'
    fit_policy: str = 'crop'
    transition: str = 'Cut'
    transition_frames: int = 0

    @property
    def frames(self):
        return self.end_frame - self.start_frame


@dataclass
class RenderPlan:
    audio_path: str
    audio_fingerprint: str
    audio_duration: float
    source_key: str
    transcript_fingerprint: str
    settings: RenderSettings
    segments: list[PlannedSegment] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data['settings'] = RenderSettings(**data['settings'])
        data['segments'] = [PlannedSegment(**dict(s, camera=CameraFrame(**s['camera']))) for s in data['segments']]
        return cls(**data)


def build_plan(pipeline, settings=None):
    """Associate original sentence IDs with retained word IDs, never rescale time."""
    source = pipeline.export_input
    if not source:
        raise ValueError('Render current audio in Voice Leveling first.')
    if fingerprint(source['path']) != source['output_hash']:
        raise ValueError('The leveled audio changed. Render it again in Voice Leveling.')
    transcript = pipeline.data.get('transcript') or {}
    derived = json.loads(Path(source['transcript_path']).read_text())
    if derived.get('source_id') != transcript.get('source_id'):
        raise ValueError('The leveled transcript belongs to different source audio.')
    retained = {w['id']: w for w in derived.get('words', []) if w.get('start') is not None and w.get('end') is not None}
    text = transcript_text(transcript)
    words, offset = [], 0
    for word in transcript.get('words', []):
        token = word['text'].strip()
        words.append((offset, offset + len(token), word['id']))
        offset += len(token) + 1
    key = source_key(transcript)
    stills = pipeline.data.get('stills', {})
    groups = {g[0]: g for g in stills.get('groups', {}).get(key, [])}
    images = {}
    for image in stills.get('images', []):
        if (image['source'] == key and Path(image['path']).is_file() and
                image.get('sentence_ids', [image['sentence_id']]) == groups.get(image['sentence_id'], [image['sentence_id']])):
            images[image['sentence_id']] = image
    settings = settings or RenderSettings()
    total = math.ceil(source['duration'] * settings.frame_rate)
    plan = RenderPlan(source['path'], source['output_hash'], source['duration'], key,
                      fingerprint(source['transcript_path']), settings)
    cursor = 0
    for sentence in still_sentences(transcript, stills):
        start = text.find(sentence.text, cursor)
        if start < 0:
            raise ValueError('Cannot match sentence text to word timing.')
        end = start + len(sentence.text)
        cursor = end
        timed = [retained[i] for a, b, i in words if a < end and start < b and i in retained]
        if not timed:
            continue  # Entire sentence was removed from the narration.
        image = images.get(sentence.id)
        if not image:
            raise ValueError(f'Generate a still for sentence {sentence.id} in Stills first.')
        frame = max(0, round(min(w['start'] for w in timed) * settings.frame_rate))
        if frame >= total or (plan.segments and frame <= plan.segments[-1].start_frame):
            raise ValueError(f'Sentence {sentence.id} has overlapping or too-short timing at this frame rate.')
        if plan.segments:
            plan.segments[-1].end_frame = frame
        movement = MOVEMENTS[(len(plan.segments)) % (len(MOVEMENTS) - 1)]
        plan.segments.append(PlannedSegment(image['path'], fingerprint(image['path']),
            frame if plan.segments else 0, total, settings.width, settings.height,
            camera_for(movement), sentence.id, sentence.text, movement))
    validate_plan(plan)
    return plan


def validate_plan(plan):
    s = plan.settings
    if not (16 <= s.width <= 8192 and 16 <= s.height <= 8192 and 1 <= s.frame_rate <= 120):
        raise ValueError('Invalid video dimensions or frame rate.')
    if not math.isfinite(plan.audio_duration) or plan.audio_duration <= 0 or not plan.segments:
        raise ValueError('No timed stills. Transcribe and generate stills first.')
    position = 0
    for clip in plan.segments:
        if clip.start_frame != position or clip.end_frame <= position:
            raise ValueError('Timeline cuts must be consecutive with at least one frame per still.')
        if (clip.width, clip.height) != (s.width, s.height) or clip.camera != camera_for(clip.movement):
            raise ValueError('Invalid camera or video geometry.')
        if fingerprint(clip.source_path) != clip.source_fingerprint:
            raise ValueError(f'Still {clip.sentence_id} changed. Build the timeline again.')
        position = clip.end_frame
    if position != math.ceil(plan.audio_duration * s.frame_rate):
        raise ValueError('The timeline must cover the entire leveled audio.')
    if fingerprint(plan.audio_path) != plan.audio_fingerprint:
        raise ValueError('Leveled audio changed. Build the timeline again.')


def check_current(pipeline, plan):
    source = pipeline.export_input
    sentences = {s.id: s.text for s in still_sentences(pipeline.data.get('transcript'),
                                                     pipeline.data.get('stills', {}))}
    if (not source or source['output_hash'] != plan.audio_fingerprint or
            source['path'] != plan.audio_path or source_key(pipeline.data.get('transcript')) != plan.source_key or
            fingerprint(source['transcript_path']) != plan.transcript_fingerprint or
            any(sentences.get(s.sentence_id) != s.text for s in plan.segments)):
        raise ValueError('Timeline is out of date. Build it again using current leveled audio.')
