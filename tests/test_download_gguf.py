import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.download_gguf import download


class FakeResponse(io.BytesIO):
    def __init__(self, data, status, content_range=''):
        super().__init__(data)
        self.status = status
        self.headers = {'Content-Range': content_range}


class DownloadTests(unittest.TestCase):
    def test_resume_partial_download(self):
        data = b'complete model'
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'model.gguf'
            destination.with_suffix('.gguf.part').write_bytes(data[:5])
            def urlopen(request):
                self.assertEqual(request.get_header('Range'), 'bytes=5-')
                return FakeResponse(data[5:], 206, f'bytes 5-{len(data)-1}/{len(data)}')
            with patch('scripts.download_gguf.urllib.request.urlopen', side_effect=urlopen):
                download('https://example.invalid/model', destination, hashlib.sha256(data).hexdigest())
            self.assertEqual(destination.read_bytes(), data)
            self.assertFalse(destination.with_suffix('.gguf.part').exists())

    def test_restart_when_server_ignores_range(self):
        data = b'complete model'
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'model.gguf'
            destination.with_suffix('.gguf.part').write_bytes(b'old')
            with patch('scripts.download_gguf.urllib.request.urlopen', return_value=FakeResponse(data, 200)):
                download('https://example.invalid/model', destination, hashlib.sha256(data).hexdigest())
            self.assertEqual(destination.read_bytes(), data)


if __name__ == '__main__':
    unittest.main()
