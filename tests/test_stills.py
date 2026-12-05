import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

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
                self.assertFalse(image_exists([first], 'source', dict(shot, sentence_ids=[1, 2])))
                self.assertEqual(requests[0][0], '/v1/images/generations')
                self.assertEqual(requests[0][1]['prompt'], image_prompt(shot))
                self.assertEqual(requests[0][1]['model'], 'gpt-image-2')
                self.assertEqual(requests[0][2], 'Bearer private-key')
                self.assertNotIn('private-key', json.dumps(first))
                Handler.fail = True
                with self.assertRaises(GenerationError): generate_image(*args, **kwargs)
                self.assertEqual(len(list(Path(directory).glob('*.png'))), 2)
                Path(first['path']).unlink()
                self.assertFalse(image_exists([first], 'source', shot))
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_http_error_explains_model_failure_and_preserves_files(self):
        shot = dict(sentence_id=1, prompt='An illustrated tree.')
        body = BytesIO(json.dumps({'error': {
            'message': "The model 'gpt-image-1.5' does not exist.",
            'param': 'model', 'code': 'invalid_value'}}).encode())
        error = HTTPError('https://api.openai.com/v1/images/generations', 400, 'Bad Request', {}, body)
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / 'completed.png'
            saved.write_bytes(PNG)
            with patch('auk_local.stills.urlopen', side_effect=error):
                with self.assertRaises(GenerationError) as raised:
                    generate_image(shot, 'source', directory, 'private-key')
            self.assertIn("The model 'gpt-image-1.5' does not exist.", str(raised.exception))
            self.assertIn('Settings → Stills', str(raised.exception))
            self.assertEqual(list(Path(directory).iterdir()), [saved])
            self.assertEqual(saved.read_bytes(), PNG)
        self.assertTrue(body.closed)

    def test_http_error_diagnostics_handle_invalid_bodies_and_hide_private_data(self):
        shot = dict(sentence_id=1, prompt='Private illustration prompt.')
        bodies = [b'<html>Proxy failure</html>', b'[]', b'{"error": null}',
                  b'{"error": {"message": 42}}', b'x' * 65537,
                  json.dumps({'error': {'message': 'Rejected private-key: ' + image_prompt(shot)}}).encode()]
        for raw in bodies:
            with self.subTest(body=raw[:40]), tempfile.TemporaryDirectory() as directory:
                body = BytesIO(raw)
                error = HTTPError('https://api.openai.com/v1/images/generations', 400, 'Bad Request', {}, body)
                with patch('auk_local.stills.urlopen', side_effect=error):
                    with self.assertRaises(GenerationError) as raised:
                        generate_image(shot, 'source', directory, 'private-key')
                message = str(raised.exception)
                self.assertIn('HTTP 400', message)
                self.assertNotIn('private-key', message)
                self.assertNotIn(shot['prompt'], message)
                self.assertNotIn('<html>', message)
                self.assertEqual(list(Path(directory).iterdir()), [])
                self.assertTrue(body.closed)

    def test_transcript_identity_includes_audio_and_words(self):
        first = dict(source_id='one', words=[dict(text=' Dr.'), dict(text='Smith speaks.'), dict(text='Hello!')])
        self.assertEqual(transcript_text(first), 'Dr. Smith speaks. Hello!')
        self.assertNotEqual(source_key(first), source_key(dict(first, source_id='two')))
        self.assertEqual(transcript_text(None), '')

if __name__ == '__main__': unittest.main()
