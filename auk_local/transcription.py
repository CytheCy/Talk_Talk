"""Portable transcription records and replaceable local provider contract."""
from dataclasses import dataclass, asdict, field
from typing import Protocol
import math
import re
import uuid


def normalize(text):
    return ' '.join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.casefold()))


@dataclass
class Word:
    text: str
    start: float
    end: float
    source_id: str
    model: str
    version: str
    segment_id: str
    confidence: float | None = None
    alignment_confidence: float | None = None
    classification: str | None = None
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    normalized: str = ''
    uncertain: bool = False

    def __post_init__(self):
        self.normalized = normalize(self.text)


class TranscriptionProvider(Protocol):
    def transcribe(self, source, settings, progress, checkpoint): ...


def parse_words(words, source, model, version, segment, offset=0.):
    result = []
    for w in words:
        def get(key, default=None):
            return w.get(key, default) if isinstance(w, dict) else getattr(w, key, default)
        start, end = float(get('start')), float(get('end'))
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError('Non-finite word timestamps from transcription provider.')
        start, end = start+offset, end+offset
        uncertain = start < 0 or end > source['duration'] or end <= start
        start, end = max(0., start), min(source['duration'], end)
        if end < start:
            start = end = max(0., min(source['duration'], start))
        word = Word(str(get('word', get('text', ''))), start, end, source['id'], model, version,
                    str(segment), get('probability', get('confidence')),
                    get('timing_confidence', get('alignment_confidence')), get('kind', get('classification')), uncertain=uncertain)
        result.append(asdict(word))
    return result


def validate_transcript(data, source):
    if not source or data.get('source_id') != source['id'] or data.get('version') != 1:
        raise ValueError('Transcript belongs to different audio or schema.')
    ids = set()
    for w in data['words']:
        if w['id'] in ids or w['source_id'] != source['id']:
            raise ValueError('Duplicate word identifier or wrong source.')
        ids.add(w['id'])
        if not all(math.isfinite(w[k]) for k in ('start','end')) or not 0 <= w['start'] <= w['end'] <= source['duration'] + 1e-6:
            raise ValueError('Invalid word timestamps.')
        for key in ('confidence', 'alignment_confidence'):
            v = w.get(key)
            if v is not None and (not math.isfinite(v) or not 0 <= v <= 1):
                raise ValueError('Invalid word confidence.')


def owned_words(words, begin, end, final=False):
    """Assign overlap by timestamp midpoint; never collapse legitimate repetitions."""
    return [w for w in words if begin <= (w['start']+w['end'])/2 and
            ((w['start']+w['end'])/2 < end or final and (w['start']+w['end'])/2 <= end)]


def merge_blocks(blocks):
    """Suppress only a seam word with the same text and strongly overlapping time.

    Disjoint adjacent repetitions remain separate words, regardless of text.
    """
    merged=[]
    for block in blocks:
        words=list(block['words'])
        if merged and words:
            left,right=merged[-1],words[0]
            overlap=min(left['end'],right['end'])-max(left['start'],right['start'])
            shorter=min(left['end']-left['start'],right['end']-right['start'])
            if left['normalized']==right['normalized'] and shorter>0 and overlap>shorter*.5:
                words=words[1:]
        merged.extend(words)
    return merged
