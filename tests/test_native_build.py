import json
from pathlib import Path
import tempfile
import unittest
from auk_local.native_build import manifest,verify

class NativeBuildTests(unittest.TestCase):
    def test_patch_and_binary_mutations_require_rebuild(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);binary=root/'binary';patch=root/'patch';spec=root/'spec';record=root/'record.json'
            for file in [binary,patch,spec]:file.write_bytes(b'fixture')
            record.write_text(json.dumps(manifest(binary,patch,spec)));verify(record,binary,patch,spec)
            for file in [binary,patch,spec]:
                file.write_bytes(b'changed')
                with self.assertRaisesRegex(RuntimeError,'rebuild'):verify(record,binary,patch,spec)
                file.write_bytes(b'fixture')
