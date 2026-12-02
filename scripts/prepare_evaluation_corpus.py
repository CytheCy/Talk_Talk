"""Pinned, transcribed single-speaker speech fixtures with controlled added noise."""
from pathlib import Path
import hashlib,io,json,urllib.request
import numpy as np,pyarrow.parquet as pq,soundfile as sf
ROOT=Path(__file__).resolve().parents[1];meta=json.loads((ROOT/'artifacts/corpus-source.json').read_text());repo=meta['id'];revision=meta['sha'];entry=next(f for f in meta['siblings'] if f['rfilename'].endswith('.parquet'));cache=ROOT/'cache/evaluation-corpus.parquet'
if not cache.exists():urllib.request.urlretrieve(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{entry["rfilename"]}',cache)
if hashlib.file_digest(cache.open('rb'),'sha256').hexdigest()!=entry['lfs']['sha256']:raise RuntimeError('Corpus integrity mismatch')
rows=pq.read_table(cache).to_pylist();speakers={r['speaker_id'] for r in rows}
if len(speakers)!=1:raise RuntimeError('Fixture requires one speaker')
segments=[]
for row in rows:
 x,sr=sf.read(io.BytesIO(row['audio']['bytes']),dtype='float32')
 if sr!=16000 or x.ndim!=1:raise RuntimeError('Unexpected source format')
 segments.append((x,row['id'],row['text']))
folder=ROOT/'artifacts/evaluation';folder.mkdir(exist_ok=True)
for duration in [5,15,30,60,300,900,1800]:
 target=duration*16000;parts=[];selected=[];position=0;index=0
 while position<target:
  x,uid,text=segments[index%len(segments)];index+=1;gap=3200 if position else 0
  if len(x)+gap>target-position:
   fit=[s for s in segments if len(s[0])+gap<=target-position]
   if not fit:break
   x,uid,text=max(fit,key=lambda s:len(s[0]))
  if gap:parts.append(np.zeros(gap,np.float32));position+=gap
  selected.append(dict(id=uid,text=text,start=position/16000,end=(position+len(x))/16000));parts.append(x);position+=len(x)
 clean=np.pad(np.concatenate(parts),(0,target-position));rng=np.random.default_rng(20261201)
 noise=rng.normal(0,1,target).astype(np.float32);noise[1:]=.7*noise[1:]+.3*noise[:-1]
 t=np.arange(target,dtype=np.float32)/16000;noise+=np.sin(2*np.pi*100*t)+.4*np.sin(2*np.pi*200*t)
 noise*=np.sqrt((clean**2).mean())/10**(15/20)/np.sqrt((noise**2).mean());noisy=clean+noise
 sf.write(folder/f'clean-{duration}s.wav',clean,16000,subtype='FLOAT');sf.write(folder/f'input-{duration}s.wav',noisy,16000,subtype='FLOAT')
 report=dict(repository=repo,revision=revision,speaker_id=next(iter(speakers)),sample_rate=16000,duration=duration,added_noise_snr_db=15,unique_source_utterances=len({r['id'] for r in selected}),source_utterances_repeated=len(selected)>len({r['id'] for r in selected}),utterances=selected,transcript=' '.join(r['text'] for r in selected))
 (folder/f'input-{duration}s.json').write_text(json.dumps(report,indent=2)+'\n');print(duration,len(selected),len({r['id'] for r in selected}),flush=True)
