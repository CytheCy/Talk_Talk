"""Deterministic transcript matching; ambiguous speech always needs review."""
from dataclasses import dataclass, asdict
import math
import re
from .pipeline import Event, atomic_json
from .transcription import normalize

CATEGORIES = ('Vocal fillers', 'Filler phrases', 'Context-dependent words', 'Repeated words', 'False starts', 'Stutters')
VOCALS = 'um umm uh uhh erm er uhm ah ehm hmm'.split()
PHRASES = ['you know', 'i mean', 'sort of', 'kind of', 'or something', 'and stuff', 'and things like that', 'if you know what i mean']
CONTEXT = 'like basically actually literally honestly anyway well so right okay really just'.split()


def default_dictionary():
    return [dict(text=t,category=c,enabled=True,requires_review=c!='Vocal fillers',action='Remove')
            for c,items in zip(CATEGORIES,(VOCALS,PHRASES,CONTEXT)) for t in items]


def validate_dictionary(entries):
    seen = set()
    for entry in entries:
        text = normalize(entry['text'])
        if not text or text in seen or entry['category'] not in CATEGORIES or entry['action'] not in ('Remove','Silence','Reduce Volume','Keep'):
            raise ValueError('Dictionary entries need unique words/phrases, a category and valid action.')
        if any(type(entry[k]) is not bool for k in ('enabled','requires_review')):
            raise ValueError('Dictionary flags must be booleans.')
        seen.add(text)
    return entries


def export_dictionary(path, entries):
    atomic_json(path, dict(version=1, entries=validate_dictionary(entries)))


def import_dictionary(path):
    import json
    from pathlib import Path
    data = json.loads(Path(path).read_text())
    if data.get('version') != 1:
        raise ValueError('Unsupported dictionary schema.')
    return validate_dictionary(data['entries'])


@dataclass
class FillerSettings:
    categories: tuple = CATEGORIES
    minimum_confidence: float = 0.
    padding: float = 0.
    auto_select: bool = False
    protect_adjacent: bool = True

    def validate(self):
        if any(c not in CATEGORIES for c in self.categories) or not math.isfinite(self.padding) or not 0 <= self.padding <= .2 or not 0 <= self.minimum_confidence <= 1:
            raise ValueError('Invalid filler detection settings.')


def detect(transcript, source, dictionary, settings):
    from .transcription import validate_transcript
    validate_transcript(transcript,source)
    validate_dictionary(dictionary)
    settings.validate()
    words = transcript['words']
    tokens = [w['normalized'] for w in words]
    candidates = []
    for i,w in enumerate(words):
        for entry in dictionary:
            phrase = normalize(entry['text']).split()
            if entry['enabled'] and entry['category'] in settings.categories and (tokens[i:i+len(phrase)] == phrase or entry['category']=='Vocal fillers' and len(phrase)==1 and re.fullmatch(re.escape(phrase[0][0])+r'+'.join(map(re.escape,phrase[0][1:]))+r'+', tokens[i]) is not None):
                candidates.append((i,i+len(phrase),entry['category'],entry))
        if 'Repeated words' in settings.categories and i+1<len(words) and tokens[i] and tokens[i]==tokens[i+1] and words[i+1]['start']-w['end'] < .8:
            # Propose first occurrence only; emphasis cannot be inferred from tokens.
            candidates.append((i,i+1,'Repeated words',{}))
        cutoff = bool(re.search(r'[-–—]\s*$', w['text']))
        stutter = bool(re.match(r'^(\w{1,2})[-–—]\1[-–—]', w['text'], re.IGNORECASE)) or (
            cutoff and len(tokens[i])<=2 and i+1<len(words) and tokens[i] and tokens[i+1].startswith(tokens[i]))
        if stutter and 'Stutters' in settings.categories:
            candidates.append((i,i+1,'Stutters',{}))
        elif cutoff and 'False starts' in settings.categories:
            candidates.append((i,i+1,'False starts',{}))
    events = []
    # Prefer longest phrases, then dictionary entries, with no overlapping detections.
    occupied = set()
    for i,j,category,entry in sorted(candidates,key=lambda c: (-(c[1]-c[0]),c[0])):
        if occupied.intersection(range(i,j)):
            continue
        selected = words[i:j]
        scores = [w['confidence'] for w in selected if w.get('confidence') is not None]
        score = min(scores) if scores else None
        if score is not None and score < settings.minimum_confidence:
            continue
        start,end = selected[0]['start'],selected[-1]['end']
        if end<=start or any(w.get('uncertain') for w in selected):
            continue
        previous = words[i-1]['end'] if i else 0.
        following = words[j]['start'] if j<len(words) else source['duration']
        # Protect speech even when adjacent-word protection is unchecked: overlapping
        # model boundaries are never safe removal candidates.
        uncertain = start < previous or end > following
        if settings.protect_adjacent:
            start,end = max((previous+start)/2,start-settings.padding),min((following+end)/2,end+settings.padding)
        if end<=start:
            continue
        uncertain = uncertain or end-start < .06 or score is None or score < .8 or any(w.get('alignment_confidence') is not None and w['alignment_confidence'] < .6 for w in selected)
        ambiguous = category!='Vocal fillers' or entry.get('requires_review',True) or uncertain
        enabled = settings.auto_select and not ambiguous
        event = Event(source['id'],category,start,end,score=score,model=selected[0]['model'],
            model_version=selected[0]['version'],method='verbatim-token-sequence',action=entry.get('action','Remove'),
            enabled=enabled,requires_review=not enabled,speech_overlap=uncertain,stage='fillers',
            text=' '.join(w['text'] for w in selected),word_ids=[w['id'] for w in selected],
            review_status='approved' if enabled else 'pending')
        events.append(event)
        occupied.update(range(i,j))
    ordered=[]
    for event in sorted(events,key=lambda e:e.start):
        if ordered and event.start < ordered[-1].end:
            ordered[-1].enabled=False
            ordered[-1].requires_review=True
            ordered[-1].review_status='pending'
            continue
        ordered.append(event)
    return ordered


def conflicts(events, other):
    for event in events:
        event.conflicts = [e['id'] for e in other if event.start<e['end'] and e['start']<event.end]
    return events


def cleaned_text(transcript, events):
    removed = {wid for e in events if e.enabled and e.review_status=='approved' and e.action=='Remove' for wid in e.word_ids}
    return ' '.join(w['text'] for w in transcript['words'] if w['id'] not in removed)
