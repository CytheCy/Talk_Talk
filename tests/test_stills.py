import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest

from auk_local.stills import generate_image, image_exists, image_prompt, source_key, transcript_text
from auk_local.storyboard.provider import GenerationError

PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aN1cAAAAASUVORK5CYII=')


class Images(unittest.TestCase):
    def test_http_image_versions_and_failure_preserve_completed_work(self):
        requests = []
        class Handler(BaseHTTPRequestHandler):
            fail = False
            def log_message(self, *_): pass
            def do_POST(self):
                requests.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length']))), self.headers['Authorization']))
                if self.fail:
                    self.send_response(429); self.end_headers(); return
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps({'data': [{'b64_json': base64.b64encode(PNG).decode()}]}).encode())
        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                shot = dict(sentence_id=1, prompt='An illustrated tree.')
                args = (shot, 'source', directory, 'private-key')
                kwargs = dict(endpoint=f'http://127.0.0.1:{server.server_port}/v1')
                first = generate_image(*args, **kwargs)
                second = generate_image(*args, **kwargs)
                self.assertNotEqual(first['path'], second['path'])
                self.assertEqual(Path(first['path']).read_bytes(), PNG)
                self.assertTrue(image_exists([first], 'source', shot))
                self.assertFalse(image_exists([first], 'other-source', shot))
                self.assertFalse(image_exists([first], 'source', dict(shot, prompt='Different.')))
                self.assertEqual(requests[0][0], '/v1/images/generations')
                self.assertEqual(requests[0][1]['prompt'], image_prompt(shot))
                self.assertEqual(requests[0][2], 'Bearer private-key')
                self.assertNotIn('private-key', json.dumps(first))
                Handler.fail = True
                with self.assertRaises(GenerationError): generate_image(*args, **kwargs)
                self.assertEqual(len(list(Path(directory).glob('*.png'))), 2)
                Path(first['path']).unlink()
                self.assertFalse(image_exists([first], 'source', shot))
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_transcript_identity_includes_audio_and_words(self):
        first = dict(source_id='one', words=[dict(text=' Dr.'), dict(text='Smith speaks.'), dict(text='Hello!')])
        self.assertEqual(transcript_text(first), 'Dr. Smith speaks. Hello!')
        self.assertNotEqual(source_key(first), source_key(dict(first, source_id='two')))
        self.assertEqual(transcript_text(None), '')

if __name__ == '__main__': unittest.main()
