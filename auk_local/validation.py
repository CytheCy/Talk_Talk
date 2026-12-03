"""Reference metrics only for explicitly complete, source-bound manual labels."""
import math
from .pauses import union


def annotation_metrics(reference, predictions, plan, source_hash):
    if reference.get('source_hash')!=source_hash:raise ValueError('Annotation source hash mismatch')
    result={}
    for family in ('unwanted','fillers','pauses'):
        if family not in reference.get('complete_families',[]):
            result[family]=dict(status='Not measured: annotations are absent or incomplete');continue
        truth=[e for e in reference.get('events',[]) if e['family']==family]
        predicted=[e for e in predictions if e.get('stage')==family]
        for e in truth:
            if not all(math.isfinite(e[k]) for k in ('start','end')) or not 0<=e['start']<e['end']:raise ValueError('Invalid reference interval')
        candidates=[]
        for i,a in enumerate(truth):
            for j,b in enumerate(predicted):
                overlap=max(0,min(a['end'],b['end'])-max(a['start'],b['start']))
                iou=overlap/(max(a['end'],b['end'])-min(a['start'],b['start']))
                if a['category']==b['category'] and iou>=.3:candidates.append((iou,i,j))
        used_a=set();used_b=set();errors=[]
        for _,i,j in sorted(candidates,reverse=True):
            if i in used_a or j in used_b:continue
            used_a.add(i);used_b.add(j)
            errors.extend([abs(truth[i]['start']-predicted[j]['start']),abs(truth[i]['end']-predicted[j]['end'])])
        tp=len(used_a)
        result[family]=dict(true_positives=tp,false_positives=len(predicted)-tp,false_negatives=len(truth)-tp,precision=tp/len(predicted) if predicted else None,recall=tp/len(truth) if truth else None,matched_boundary_mean_absolute_seconds=sum(errors)/len(errors) if errors else None,matching='one-to-one same-category IoU >= 0.3')
    if 'protected_speech' in reference:
        rate=plan['source']['sample_rate'];cuts=union([[op['start']/rate,op['end']/rate] for op in plan['operations'] if op['action']=='Remove'])
        speech=union(reference['protected_speech'])
        result['unintended_speech_removal_seconds']=sum(max(0,min(b,d)-max(a,c)) for a,b in speech for c,d in cuts)
    else:result['unintended_speech_removal_seconds']=None
    return result
