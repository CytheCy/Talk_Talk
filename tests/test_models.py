import hashlib
from pathlib import Path
import tempfile
import unittest
from auk_local.models import verify_file

class ModelIntegrityTests(unittest.TestCase):
    def test_payload_mutation_fails_even_when_size_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'weights';data=b'original trained tensor';path.write_bytes(data)
            metadata={'size':len(data),'lfs':{'sha256':hashlib.sha256(data).hexdigest()}}
            self.assertTrue(verify_file(path,metadata)['hash_verified'])
            path.write_bytes(b'X'+data[1:]);self.assertFalse(verify_file(path,metadata)['passed'])
            self.assertFalse(verify_file(path,metadata,False)['hash_verified'])
    def test_small_git_blob_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'config';data=b'{"model":"test"}\n';path.write_bytes(data)
            metadata={'size':len(data),'blobId':hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()}
            self.assertTrue(verify_file(path,metadata)['passed']);path.unlink();self.assertEqual(verify_file(path,metadata)['status'],'missing')
