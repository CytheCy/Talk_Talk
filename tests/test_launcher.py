import os
import fcntl
from pathlib import Path
import subprocess
import sys
import time
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class LauncherTests(unittest.TestCase):
    def test_missing_environment_reports_setup_command(self):
        if os.access(ROOT/'.venv/bin/python',os.X_OK):
            self.skipTest('AuK Python environment is installed')
        result=subprocess.run([str(ROOT/'auk-local'),'edit','--help'],cwd=ROOT,capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,1)
        self.assertIn('Python environment is missing',result.stderr)
        self.assertIn(str(ROOT/'scripts/setup_all.sh'),result.stderr)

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

    def test_help_from_external_directory_and_symlink_while_locked(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);launcher=path/'auk-local';launcher.symlink_to(ROOT/'auk-local')
            lock=path/'hardware.lock';env=dict(os.environ);env['AUK_HARDWARE_LOCK_FILE']=str(lock)
            with lock.open('w') as stream:
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                result=subprocess.run([str(launcher),'edit','--help'],cwd=path,env=env,capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('--postprocess',result.stdout)
