"""Offline ASR, speaker similarity, noise-floor and timing proxies for paired audio."""
import argparse,json,re,time
from pathlib import Path
import numpy as np,soundfile as sf,torch,torchaudio
from transformers import pipeline
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from speechbrain.inference.speaker import EncoderClassifier
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT))
from auk_local.quality import intelligibility,boundary_discontinuity
from auk_local.evaluation import asr_plan

def edit_distance(a,b):
 row=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  nxt=[i]
  for j,y in enumerate(b,1):nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(x!=y)))
  row=nxt
 return row[-1]

def load(path):
 y,sr=sf.read(path,dtype='float32',always_2d=True);y=torch.from_numpy(y.mean(axis=1).copy())
 return torchaudio.functional.resample(y,sr,16000) if sr!=16000 else y

def speaker_windows(model,waveform,seconds=30):
 # Bound memory independently of recording length; preserve unaggregated windows
 # for detecting local identity drift that a whole-recording average can hide.
 embeddings=[]
 with torch.inference_mode():
  for start in range(0,len(waveform),seconds*16000):
   segment=waveform[start:start+seconds*16000]
   value=model.encode_batch(segment[None]).flatten()
   embeddings.append(torch.nn.functional.normalize(value,dim=0))
 return embeddings

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clean',required=True);p.add_argument('--input',required=True);p.add_argument('--output',nargs='+',required=True);p.add_argument('--transcript');p.add_argument('--asr-sample-duration',type=float);p.add_argument('--report',required=True);a=p.parse_args();torch.set_num_threads(4)
 clean=load(a.clean);noisy=load(a.input)
 asr=pipeline('automatic-speech-recognition',model=str(ROOT/'models/evaluation-whisper-small'),device='cpu',torch_dtype=torch.float32)
 speaker=EncoderClassifier.from_hparams(source=str(ROOT/'models/evaluation-ecapa'),savedir=str(ROOT/'cache/ecapa-runtime'),overrides={'pretrained_path':str(ROOT/'models/evaluation-ecapa')},run_opts={'device':'cpu'})
 normalizer=EnglishTextNormalizer(json.loads((ROOT/'models/evaluation-whisper-small/normalizer.json').read_text()))
 metadata=json.loads(Path(a.transcript).read_text()) if a.transcript else None
 plan=asr_plan(metadata,len(clean)/16000,a.asr_sample_duration)
 expected=normalizer(plan['transcript']).split() if plan['transcript'] else None
 def asr_audio(waveform):
  if plan['intervals'] is None:return waveform.numpy()
  pieces=[]
  for start,end in plan['intervals']:pieces.extend([waveform[round(start*16000):round(end*16000)].numpy(),np.zeros(4800,np.float32)])
  return np.concatenate(pieces)

 clean_embeddings=speaker_windows(speaker,clean);embedding=torch.stack(clean_embeddings).mean(0)
 n=min(len(clean),len(noisy));frame=320;blocks=n//frame
 mask=(clean[:blocks*frame].reshape(-1,frame).square().mean(1).sqrt()<1e-5).repeat_interleave(frame)
 noise_floor=float(noisy[:len(mask)][mask].square().mean().sqrt()) if mask.any() else None
 rows=[]
 for path in [a.input]+a.output:
  y=load(path);start=time.perf_counter();text=asr({'array':asr_audio(y),'sampling_rate':16000},chunk_length_s=30,generate_kwargs={'task':'transcribe','language':'english','max_new_tokens':256})['text'];words=normalizer(text).split()
  encoded=speaker_windows(speaker,y);e=torch.stack(encoded).mean(0);cosine=float(torch.nn.functional.cosine_similarity(embedding,e,dim=0))
  window_cosines=[float(torch.nn.functional.cosine_similarity(a,b,dim=0)) for a,b in zip(clean_embeddings,encoded)]
  count=min(len(clean),len(y));signal=clean[:count].numpy();out=y[:count].numpy();gain=float(np.dot(out,signal)/max(float(np.dot(signal,signal)),1e-12));target=gain*signal;error=out-target;sdr=float(10*np.log10(max(float(np.dot(target,target)),1e-12)/max(float(np.dot(error,error)),1e-12)))
  row=dict(file=path,text=text,asr_scope=plan['scope'],asr_recording_coverage_fraction=plan['coverage_fraction'],seconds=len(y)/16000,finite=bool(torch.isfinite(y).all()),speaker_cosine_vs_clean=cosine,speaker_window_cosines=window_cosines,speaker_window_min_cosine=min(window_cosines),si_sdr_db_waveform_proxy=sdr,evaluation_seconds=time.perf_counter()-start)
  row['paired_intelligibility']=intelligibility(signal,out,16000);row['boundary_discontinuity']=boundary_discontinuity(out,16000)
  if expected:row['wer_vs_ground_truth']=edit_distance(expected,words)/max(1,len(expected))
  if rows:row['wer_vs_input_asr']=edit_distance(normalizer(rows[0]['text']).split(),words)/max(1,len(normalizer(rows[0]['text']).split()))
  if noise_floor and len(y)>=len(mask):
   rms=float(y[:len(mask)][mask].square().mean().sqrt());row['known_silence_noise_reduction_db']=float(20*np.log10(max(noise_floor,1e-12)/max(rms,1e-12)))
  rows.append(row);Path(a.report).write_text(json.dumps(dict(evaluation_devices={'asr':'CPU','speaker':'CPU'},speaker_aggregation='mean of normalized embeddings in consecutive windows up to 30 seconds',asr_plan=plan,proxies_require_listening=True,results=rows),indent=2)+'\n');print(row,flush=True)
if __name__=='__main__':main()
