"""Deterministic, explicit transcript coverage for expensive long-file ASR."""
def asr_plan(metadata,duration,sample_seconds=None):
    transcript=metadata.get('transcript') if metadata else None
    if sample_seconds is None or duration<=3*sample_seconds:
        return dict(scope='full_recording',intervals=None,transcript=transcript,coverage_seconds=duration,coverage_fraction=1.)
    if sample_seconds<=0 or not metadata or not metadata.get('utterances'):raise ValueError('Sampled ASR needs positive windows and timestamped human transcripts')
    starts=[0.,(duration-sample_seconds)/2,duration-sample_seconds];intervals=[];texts=[];used=set()
    for begin in starts:
        selected=[(i,u) for i,u in enumerate(metadata['utterances']) if i not in used and u['start']>=begin and u['end']<=begin+sample_seconds]
        if not selected:raise ValueError('No complete reference utterance in an ASR sampling region')
        intervals.append((max(0.,selected[0][1]['start']-.1),min(duration,selected[-1][1]['end']+.1)))
        for i,u in selected:used.add(i);texts.append(u['text'])
    coverage=sum(end-start for start,end in intervals)
    return dict(scope='beginning_middle_end_complete_utterances',intervals=intervals,transcript=' '.join(texts),coverage_seconds=coverage,coverage_fraction=coverage/duration)
