import json,urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download
repo='openai/whisper-small'
metadata=json.load(urllib.request.urlopen('https://huggingface.co/api/models/'+repo))
revision=metadata['sha']
folder=Path('models/evaluation-whisper-small')
snapshot_download(repo,revision=revision,local_dir=folder,allow_patterns=['*.json','*.txt','*.safetensors','*.tiktoken'])
(folder/'source.json').write_text(json.dumps(dict(repository=repo,revision=revision),indent=2)+'\n')
