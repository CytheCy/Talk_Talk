"""Replaceable local detector and conservative approximate event boundaries."""
from dataclasses import dataclass, field
from bisect import bisect_left, bisect_right
from typing import Protocol
import numpy as np
from .pipeline import CATEGORIES, Event


@dataclass
class DetectionSettings:
    categories: list = field(default_factory=lambda: [c for c in CATEGORIES if c != 'Breathing'])
    sensitivity: float = 1.0
    thresholds: dict = field(default_factory=lambda: dict.fromkeys(CATEGORIES, .35))
    minimum_duration: float = .06
    padding: float = .04
    merge_interval: float = .08
    auto_select: bool = False
    protect_speech: bool = True

    def validate(self):
        if not set(self.categories) <= set(CATEGORIES):
            raise ValueError('Unknown detection category.')
        if not .5 <= self.sensitivity <= 2 or not 0 <= self.padding <= 1 or not 0 <= self.merge_interval <= 1 or not .01 <= self.minimum_duration <= 5:
            raise ValueError('Invalid detection settings.')
        if any(not 0 <= self.thresholds.get(c, -1) <= 1 for c in CATEGORIES):
            raise ValueError('Invalid category threshold.')


class Detector(Protocol):
    name: str
    version: str
    window_samples: int
    def classify(self, samples: np.ndarray) -> np.ndarray: ...


class YamnetDetector:
    name = 'YAMNet'
    version = 'audioset-tflite-1'
    window_samples = 15600  # 0.975 s waveform gives one 0.96 s feature patch

    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.interpreter = Interpreter(model_path=str(path), num_threads=2)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        outputs = self.interpreter.get_output_details()
        self.output = next(o for o in outputs if o['shape'][-1] == 521)
        if list(self.input['shape']) != [self.window_samples]:
            raise ValueError('Unexpected YAMNet input shape.')

    def classify(self, samples):
        self.interpreter.set_tensor(self.input['index'], samples.astype(np.float32))
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output['index']).reshape(-1, 521).max(axis=0)


def _energy_islands(energy, zcr, threshold, offset=0):
    active = (energy > threshold) & (zcr >= 0)
    # Fill holes up to 20 ms, retain longer valleys as separate events.
    for i in range(1, len(active) - 2):
        if active[i-1] and active[i+2]:
            active[i:i+2] = True
    edges = np.diff(np.r_[False, active, False].astype(int))
    return zip((offset + np.flatnonzero(edges == 1)) * .01,
               (offset + np.flatnonzero(edges == -1)) * .01)


def refine_events(windows, energy, zcr, duration, source_id, settings):
    """10 ms energy islands intersect overlapping model evidence; never word accurate.

    Speech scores cover coarse windows, deliberately favoring false overlap flags.
    Quiet valleys split nearby transients before padding. No audio is edited.
    """
    settings.validate()
    if not len(energy):
        return []
    energy = np.asarray(energy)
    floor = float(np.percentile(energy, 20))
    threshold = max(1e-5, min(floor * 2.5, float(energy.max()) * .15))
    zcr = np.asarray(zcr)
    islands = list(_energy_islands(energy, zcr, threshold))
    candidates = []
    starts = [w['start'] for w in windows]
    ends = [w['end'] for w in windows]
    def overlapping(start, end):
        return windows[bisect_right(ends, start):bisect_left(starts, end)]

    def add_candidate(category, left, right, score, ambiguous_boundary):
        speech = any(w['speech'] >= .3 and w['start'] < right + settings.padding and w['end'] > left - settings.padding for w in overlapping(left-settings.padding,right+settings.padding))
        local_zcr = zcr[int(left*100):max(int(left*100)+1,int(right*100))]
        # Steady periodic waveforms can be voiced speech; very noisy waveforms
        # can be background artifacts. Both warrant review despite event scores.
        acoustic_uncertainty = len(local_zcr) < 2 or np.ptp(local_zcr) < .005 or np.mean(local_zcr) > .45
        ambiguous = ambiguous_boundary or speech or score < .8 or acoustic_uncertainty
        candidates.append(Event(source_id, category, max(0., left-settings.padding),
            min(duration, right+settings.padding), score=score,
            action='Keep' if speech and settings.protect_speech else 'Remove', enabled=settings.auto_select and not ambiguous and not (settings.protect_speech and speech),
            speech_overlap=speech, requires_review=ambiguous))

    for category in settings.categories:
        index = str(CATEGORIES[category])
        cutoff = settings.thresholds[category] / settings.sensitivity
        matched = set()
        for start, end in islands:
            support = [w for w in overlapping(start,end) if w['scores'][index] >= cutoff]
            if not support:
                continue
            # A continuous speaking region is not a defensible event boundary.
            left = max(start, min(w['start'] for w in support))
            right = min(end, max(w['end'] for w in support), duration)
            if right - left < settings.minimum_duration:
                continue
            matched.update(w['start'] for w in support)
            add_candidate(category, left, right, max(w['scores'][index] for w in support),
                          end - start > 1.2 or len(support) < 2)

        # Loud narration can set the recording-wide cutoff above an entire
        # quiet transient. Retry only unmatched, above-score windows locally.
        for w in windows:
            score = w['scores'][index]
            if score < cutoff or w['start'] in matched:
                continue
            first = round(w['start'] * 100)
            stop = int(np.ceil(w['end'] * 100))
            local = energy[first:stop]
            if not len(local):
                continue
            local_threshold = max(1e-5, float(np.percentile(local, 20)) * 2.5)
            if local_threshold >= threshold:
                continue
            for start, end in _energy_islands(local, zcr[first:stop], local_threshold, first):
                left = max(start, w['start'])
                right = min(end, w['end'], duration)
                if right - left >= settings.minimum_duration:
                    add_candidate(category, left, right, score, ambiguous_boundary=True)
    # Competing labels for one acoustic island are uncertain; keep strongest.
    kept = []
    for event in sorted(candidates, key=lambda e: e.score, reverse=True):
        duplicate = next((e for e in kept if min(e.end, event.end)-max(e.start, event.start) > .5 * min(e.end-e.start, event.end-event.start)), None)
        if duplicate:
            if duplicate.category != event.category:
                duplicate.requires_review = True
                duplicate.enabled = False
            continue
        kept.append(event)
    result = []
    for event in sorted(kept, key=lambda e: e.start):
        if result and result[-1].category == event.category and event.start - result[-1].end <= settings.merge_interval:
            prev = result[-1]
            # Only merge if the unpadded acoustic gap is within the requested interval.
            acoustic_gap = event.start - prev.end + 2*settings.padding
            if acoustic_gap < .06 and acoustic_gap <= settings.merge_interval:
                prev.end = max(prev.end, event.end)
                prev.score = max(prev.score, event.score)
                prev.speech_overlap |= event.speech_overlap
                prev.requires_review |= event.requires_review
                prev.enabled &= event.enabled
                continue
        result.append(event)
    return result
