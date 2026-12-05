import json
from pathlib import Path
import tempfile
from threading import Event, Thread
from http.server import BaseHTTPRequestHandler, HTTPServer
import unittest

from auk_local.storyboard.direction import NO_TEXT, PEOPLE_STYLE, SHOT_SCHEMA
from auk_local.storyboard.provider import Client, Connection, GenerationError
from auk_local.storyboard.storyboard import Cancelled, Options, generate, validate_shots
from auk_local.storyboard.text import parse_document, split_sentences
from auk_local.stills import still_sentences, source_key


BIBLE = {"title": "A visual story", "premise": "A hypothetical device reveals interiors.",
         "narrative_arc": "Introduction then consequences.", "visual_style": "Editorial cartoon.",
         "recurring_elements": ["A teal scanner."], "context_notes": ["Speculative technology."]}


def shot(sentence_id):
    return {"sentence_id": sentence_id, "intent": "Reveal hidden contents.",
            "prompt": " ".join(["Detailed illustrated cutaway with clear visual relationships."] * 22),
            "continuity": "Keep teal scanner design.", "animation": "Push in slowly."}


class FakeClient:
    def __init__(self, fail_at=None, cancel=None):
        self.calls = []
        self.fail_at = fail_at
        self.cancel = cancel

    def generate(self, task, data, schema, name):
        self.calls.append((name, data))
        if len(self.calls) == self.fail_at:
            raise GenerationError("Simulated transport failure")
        if name == "production_bible":
            return BIBLE.copy()
        if self.cancel:
            self.cancel.set()
        return {"shots": [shot(item["id"]) for item in data["requested_sentences"]]}


class TextTests(unittest.TestCase):
    def test_decimals_abbreviations_and_quotes(self):
        value = 'Dr. Smith paid $35.50. "Is it ready?" Yes! J. Smith agrees.'
        self.assertEqual(split_sentences(value), ['Dr. Smith paid $35.50.', '"Is it ready?"', 'Yes!', 'J. Smith agrees.'])

    def test_markdown_context(self):
        sentences = parse_document('# **Plants**\n\nRoots grow.\nThey seek water.\n\n```\nignore();\n```\n\n## Wildlife\n\nMoles dig.')
        self.assertEqual([s.text for s in sentences], ['Roots grow.', 'They seek water.', 'Moles dig.'])
        self.assertEqual([s.paragraph for s in sentences], [1, 1, 2])
        self.assertEqual(sentences[-1].section, 'Wildlife')


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'story.md'
        self.source = '# A world\n\nA scanner arrives. It reveals a ring. A family celebrates.'
        self.connection = Connection(api_key="secret-for-tests")

    def test_full_context_no_text_and_complete_coverage(self):
        client = FakeClient()
        state = generate(self.source, self.output, self.connection, Options(batch_size=2), client=client)
        self.assertEqual(len(state['shots']), 3)
        self.assertEqual(len(client.calls), 3)
        for _, data in client.calls:
            self.assertEqual(data['full_document'], self.source)
            self.assertEqual(len(data['sentence_map']), 3)
            self.assertEqual(data['mandatory_people_constraint'], PEOPLE_STYLE)
        text = self.output.read_text()
        self.assertEqual(text.count('## Shot '), 3)
        self.assertEqual(text.count(NO_TEXT), 4)
        self.assertEqual(text.count(PEOPLE_STYLE), 4)
        self.assertFalse(self.output.with_suffix('.partial.md').exists())
        self.assertNotIn('secret-for-tests', self.output.with_suffix('.checkpoint.json').read_text())

    def test_failure_then_resume_does_not_repeat_paid_batches(self):
        self.output.write_text('Previously reviewed file')
        with self.assertRaises(GenerationError):
            generate(self.source, self.output, self.connection, Options(batch_size=1), client=FakeClient(fail_at=3))
        self.assertEqual(self.output.read_text(), 'Previously reviewed file')
        self.assertIn('1/3 sentences', self.output.with_suffix('.partial.md').read_text())
        client = FakeClient()
        generate(self.source, self.output, self.connection, Options(batch_size=1), client=client)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[0][1]['requested_sentences'][0]['id'], 2)

    def test_cancel_keeps_previous_validated_work(self):
        cancel = Event()
        with self.assertRaises(Cancelled):
            generate(self.source, self.output, self.connection, client=FakeClient(cancel=cancel), cancel=cancel)
        self.assertFalse(self.output.exists())
        checkpoint = json.loads(self.output.with_suffix('.checkpoint.json').read_text())
        self.assertEqual(len(checkpoint['shots']), 3)
        client = FakeClient()
        generate(self.source, self.output, self.connection, client=client)
        self.assertEqual(len(client.calls), 0)

    def test_malformed_ids_or_brief_prompts_rejected(self):
        sentences = parse_document(self.source)
        with self.assertRaises(GenerationError):
            validate_shots({'shots': [shot(2), shot(1), shot(3)]}, sentences)
        invalid = shot(1)
        invalid['prompt'] = 'A scanner.'
        with self.assertRaises(GenerationError):
            validate_shots({'shots': [invalid]}, sentences[:1])

    def test_changed_source_requires_new_analysis(self):
        generate(self.source, self.output, self.connection, client=FakeClient())
        client = FakeClient()
        generate('A different story.', self.output, self.connection, client=client)
        self.assertEqual(client.calls[0][0], 'production_bible')

    def test_people_constraint_with_custom_style(self):
        client = FakeClient()
        generate(self.source, self.output, self.connection,
                 Options(style='Watercolor on blue paper.'), client=client)
        for _, data in client.calls:
            self.assertEqual(data['mandatory_people_constraint'], PEOPLE_STYLE)
        self.assertEqual(self.output.read_text().count(PEOPLE_STYLE), 4)

    def test_completed_checkpoint_needs_no_requests(self):
        generate(self.source, self.output, self.connection, client=FakeClient())
        client = FakeClient()
        generate(self.source, self.output, self.connection, client=client)
        self.assertEqual(client.calls, [])

    def test_grouped_prompts_keep_original_ids_and_resume(self):
        transcript = dict(source_id='audio', words=[dict(text='One. Two. Three.')])
        source = transcript['words'][0]['text']
        groups = dict(groups={source_key(transcript): [[1, 2]]})
        sentences = still_sentences(transcript, groups)
        client = FakeClient()
        state = generate(source, self.output, self.connection, client=client, sentences=sentences)
        self.assertEqual([s['sentence_id'] for s in state['shots']], [1, 3])
        self.assertEqual(client.calls[1][1]['requested_sentences'][0]['text'], 'One. Two.')
        self.assertIn('## Shot 003', self.output.read_text())
        self.assertIn('> One. Two.', self.output.read_text())
        client = FakeClient()
        generate(source, self.output, self.connection, client=client, sentences=sentences)
        self.assertEqual(client.calls, [])
        generate(source, self.output, self.connection, client=client)
        self.assertEqual(client.calls[0][0], 'production_bible')


class HTTPTests(unittest.TestCase):
    def test_wire_formats_for_all_providers(self):
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append((self.path, body, self.headers.get('Authorization')))
                content = json.dumps({'shots': [shot(1)]})
                if self.path == '/v1/responses':
                    result = {'status': 'completed', 'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': content}]}]}
                elif self.path == '/api/chat':
                    result = {'message': {'content': content}, 'done_reason': 'stop'}
                else:
                    result = {'choices': [{'finish_reason': 'stop', 'message': {'content': content}}]}
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())
        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for provider in ['openai', 'ollama', 'compatible']:
                base = f'http://127.0.0.1:{server.server_port}' + ('' if provider == 'ollama' else '/v1')
                client = Client(Connection(provider, 'test-model', base, 'test-key'))
                self.assertEqual(client.generate('Make shots.', {}, SHOT_SCHEMA, 'shots')['shots'][0]['sentence_id'], 1)
            self.assertEqual([v[0] for v in requests], ['/v1/responses', '/api/chat', '/v1/chat/completions'])
            self.assertFalse(requests[0][1]['store'])
            self.assertEqual(requests[0][1]['text']['format']['schema'], SHOT_SCHEMA)
            self.assertEqual(requests[1][1]['format'], SHOT_SCHEMA)
            self.assertEqual(requests[2][1]['response_format']['json_schema']['schema'], SHOT_SCHEMA)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_remote_http_rejected(self):
        with self.assertRaises(GenerationError):
            Connection(endpoint='http://example.com/v1', api_key='secret').validate()


if __name__ == '__main__':
    unittest.main()
