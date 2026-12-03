"""Stage-boundary fault injection; actual worker cancellation is tested separately."""
import tempfile
from pathlib import Path
from threading import Event
import unittest
from unittest.mock import patch
from auk_local.pipeline import Pipeline,STAGES
from auk_local.automation import Orchestrator

class ProductionReliabilityTests(unittest.TestCase):
    def test_cancellation_at_each_stage_boundary_and_restart(self):
        for stage in STAGES:
            with self.subTest(stage=stage),tempfile.TemporaryDirectory() as root:
                p=Pipeline(Path(root)/'project.json');flag=Event()
                def progress(value):
                    if value['status']=='Running':flag.set()
                with patch.object(Orchestrator,'execute') as worker:
                    result=Orchestrator(p,flag,progress).run(dict(mode='automatic',review_stops=[]),only=stage)
                    self.assertEqual(result['status'],'Cancelled');worker.assert_not_called()
                restored=Pipeline(p.path)
                self.assertEqual(restored.data['automation']['stages'][stage]['status'],'Cancelled')
    def test_each_stage_failure_persists_and_can_retry(self):
        for stage in STAGES:
            with self.subTest(stage=stage),tempfile.TemporaryDirectory() as root:
                p=Pipeline(Path(root)/'project.json');config=dict(mode='automatic',review_stops=[])
                with patch.object(Orchestrator,'execute',side_effect=RuntimeError('Injected worker failure')):
                    with self.assertRaisesRegex(RuntimeError,'Injected'):Orchestrator(p).run(config,only=stage)
                restored=Pipeline(p.path)
                self.assertEqual(restored.data['automation']['stages'][stage]['status'],'Failed')
                with patch.object(Orchestrator,'execute'):
                    self.assertEqual(Orchestrator(restored).run(config,only=stage)['status'],'Completed')
