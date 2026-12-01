import json
from pathlib import Path
records=json.loads(Path('artifacts/capabilities.json').read_text())
summary={}
for device in ['CPU','GPU','NPU']:
 rows=[r for r in records if r['device']==device]
 summary[device]={'total':len(rows),'passed':sum(bool(r.get('result',{}).get('passed')) for r in rows),'failures':[{'case':r['case'],'dtype':r['dtype'],'dynamic':r['dynamic'],'error':r.get('stderr',r.get('error',''))} for r in rows if not r.get('result',{}).get('passed')]}
Path('artifacts/capability-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print({k:{a:b for a,b in v.items() if a !='failures'} for k,v in summary.items()})
