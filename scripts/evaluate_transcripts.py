"""Local ASR agreement proxy; ASR output is not a verified human transcript."""
import argparse,json,re,time
from pathlib import Path
import torch
from transformers import pipeline

def distance(a,b):
 row=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  new=[i]
  for j,y in enumerate(b,1):new.append(min(row[j]+1,new[-1]+1,row[j-1]+(x!=y)))
  row=new
 return row[-1]

torch.set_num_threads(4)
asr=pipeline('automatic-speech-recognition',model='models/evaluation-whisper-small',device='cpu',torch_dtype=torch.float32)
parser=argparse.ArgumentParser();parser.add_argument('--files',nargs='+',default=['input-5s.wav','output-5s.wav','hybrid-5s.wav']);parser.add_argument('--report',default='artifacts/reference/asr-agreement.json');args=parser.parse_args();files=args.files
folder=Path('artifacts/reference');rows=[]
for name in files:
 start=time.perf_counter();text=asr(str(folder/name),generate_kwargs={'task':'transcribe','max_new_tokens':128})['text']
 norm=''.join(c.lower() for c in text if c.isalnum());row=dict(file=name,text=text,normalized=norm,seconds=time.perf_counter()-start)
 if rows:row['character_error_rate_vs_input_asr']=distance(rows[0]['normalized'],norm)/max(1,len(rows[0]['normalized']))
 rows.append(row);Path(args.report).write_text(json.dumps(dict(metric='ASR agreement proxy, not ground truth',results=rows),ensure_ascii=False,indent=2)+'\n');print(row,flush=True)
