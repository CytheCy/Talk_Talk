"""Offline ASR, speaker similarity, noise-floor and timing proxies for paired audio."""
import argparse,json,re,time
from pathlib import Path
import numpy as np,soundfile as sf,torch,torchaudio
from transformers import pipeline
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from speechbrain.inference.speaker import EncoderClassifier
ROOT=Path(__file__).resolve().parents[1]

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

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clean',required=True);p.add_argument('--input',required=True);p.add_argument('--output',nargs='+',required=True);p.add_argument('--transcript');p.add_argument('--report',required=True);a=p.parse_args();torch.set_num_threads(4)
 clean=load(a.clean);noisy=load(a.input)
 asr=pipeline('automatic-speech-recognition',model=str(ROOT/'models/evaluation-whisper-small'),device='cpu',torch_dtype=torch.float32)
 speaker=EncoderClassifier.from_hparams(source=str(ROOT/'models/evaluation-ecapa'),savedir=str(ROOT/'cache/ecapa-runtime'),overrides={'pretrained_path':str(ROOT/'models/evaluation-ecapa')},run_opts={'device':'cpu'})
 normalizer=EnglishTextNormalizer(json.loads((ROOT/'models/evaluation-whisper-small/normalizer.json').read_text()))
 expected=normalizer(json.loads(Path(a.transcript).read_text())['transcript']).split() if a.transcript else None
 with torch.inference_mode():embedding=speaker.encode_batch(clean[None]).flatten()
 n=min(len(clean),len(noisy));frame=320;blocks=n//frame
 mask=(clean[:blocks*frame].reshape(-1,frame).square().mean(1).sqrt()<1e-5).repeat_interleave(frame)
 noise_floor=float(noisy[:len(mask)][mask].square().mean().sqrt()) if mask.any() else None
 rows=[]
 for path in [a.input]+a.output:
  y=load(path);start=time.perf_counter();text=asr({'array':y.numpy(),'sampling_rate':16000},chunk_length_s=30,generate_kwargs={'task':'transcribe','language':'english','max_new_tokens':256})['text'];words=normalizer(text).split()
  with torch.inference_mode():e=speaker.encode_batch(y[None]).flatten();cosine=float(torch.nn.functional.cosine_similarity(embedding,e,dim=0))
  count=min(len(clean),len(y));signal=clean[:count].numpy();out=y[:count].numpy();gain=float(np.dot(out,signal)/max(float(np.dot(signal,signal)),1e-12));target=gain*signal;error=out-target;sdr=float(10*np.log10(max(float(np.dot(target,target)),1e-12)/max(float(np.dot(error,error)),1e-12)))
  row=dict(file=path,text=text,seconds=len(y)/16000,finite=bool(torch.isfinite(y).all()),speaker_cosine_vs_clean=cosine,si_sdr_db_waveform_proxy=sdr,evaluation_seconds=time.perf_counter()-start)
  if expected:row['wer_vs_ground_truth']=edit_distance(expected,words)/max(1,len(expected))
  if rows:row['wer_vs_input_asr']=edit_distance(normalizer(rows[0]['text']).split(),words)/max(1,len(normalizer(rows[0]['text']).split()))
  if noise_floor and len(y)>=len(mask):
   rms=float(y[:len(mask)][mask].square().mean().sqrt());row['known_silence_noise_reduction_db']=float(20*np.log10(max(noise_floor,1e-12)/max(rms,1e-12)))
  rows.append(row);Path(a.report).write_text(json.dumps(dict(evaluation_devices={'asr':'CPU','speaker':'CPU'},proxies_require_listening=True,results=rows),indent=2)+'\n');print(row,flush=True)
if __name__=='__main__':main()
