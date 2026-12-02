"""Verify original checkpoint and configuration payloads against pinned release hashes."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from auk_local.models import verify_models
report=verify_models('original');(ROOT/'artifacts/original-model-integrity.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
if not report['passed']:raise SystemExit(1)
