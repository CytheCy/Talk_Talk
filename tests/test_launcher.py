import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class LauncherTests(unittest.TestCase):
    def test_nested_launcher_does_not_deadlock(self):
        with tempfile.TemporaryDirectory() as directory:
            env=dict(os.environ);env.pop('AUK_HARDWARE_LOCK_HELD',None);env['AUK_HARDWARE_LOCK_FILE']=str(Path(directory)/'lock')
            result=subprocess.run([str(ROOT/'scripts/with-hardware.sh'),str(ROOT/'scripts/with-hardware.sh'),sys.executable,'-c','print("nested-ok")'],cwd=ROOT,capture_output=True,text=True,timeout=10,env=env)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(result.stdout.strip(),'nested-ok')
    def test_invalid_component_fails_before_loading(self):
        from auk_local.engine import Engine
        with self.assertRaisesRegex(ValueError,'Unverified component'):
            Engine('hybrid',assignments={'qwen':'NPU'})
