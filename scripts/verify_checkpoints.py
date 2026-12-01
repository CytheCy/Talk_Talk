import json,hashlib
from pathlib import Path
for folder in ['AuK-Flash','Qwen2.5-Omni-3B']:
    src=json.loads((Path('models')/folder/'source.json').read_text())
    print(folder,src)
