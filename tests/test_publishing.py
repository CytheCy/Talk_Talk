"""Posting copy validation and bounded model correction without network access."""
import unittest
from unittest.mock import Mock

from auk_local.storyboard.provider import GenerationError
from auk_local.storyboard.publishing import generate_copy, validate_copy


def posting_copy():
    return dict(titles=['A hidden world', 'Inside the scanner', 'A revealing discovery',
                        'What lies within?', 'Seeing beneath the surface'],
                about=' '.join(['A scanner reveals a hidden world to many curious observers.'] * 12))


class PublishingTests(unittest.TestCase):
    def test_five_titles_and_about_ready_to_copy(self):
        value = posting_copy()
        self.assertEqual(len(value['about'].split()), 120)
        client = Mock()
        client.generate.return_value = value
        text = generate_copy('A scanner arrives.', client=client)
        self.assertIn('5. Seeing beneath the surface', text)
        self.assertEqual(text.split('About\n\n')[1].strip(), value['about'])
        self.assertEqual(client.generate.call_args.args[1]['video_narration'], 'A scanner arrives.')

    def test_any_nonempty_word_count_is_accepted_without_retry(self):
        for count in (1, 112, 119, 120, 121, 500):
            with self.subTest(count=count):
                client = Mock()
                about = ' '.join(['word'] * count)
                client.generate.return_value = dict(posting_copy(), about=about)
                text = generate_copy('The narration.', client=client)
                self.assertEqual(text.split('About\n\n')[1].strip(), about)
                client.generate.assert_called_once()

    def test_empty_about_is_corrected_by_model(self):
        client = Mock()
        client.generate.side_effect = [dict(posting_copy(), about=''), posting_copy()]
        generate_copy('The narration.', client=client)
        self.assertEqual(client.generate.call_count, 2)
        repair = client.generate.call_args.args[1]
        self.assertIn('nonempty text', repair['correction_required'])
        self.assertEqual(repair['previous_output']['about'], '')

    def test_invalid_output_and_transport_failures_do_not_loop(self):
        client = Mock()
        client.generate.return_value = dict(posting_copy(), about='')
        with self.assertRaisesRegex(GenerationError, 'nonempty text'):
            generate_copy('Narration.', client=client)
        self.assertEqual(client.generate.call_count, 2)
        client.reset_mock()
        client.generate.side_effect = GenerationError('Transport failed')
        with self.assertRaisesRegex(GenerationError, 'Transport failed'):
            generate_copy('Narration.', client=client)
        client.generate.assert_called_once()

    def test_reject_missing_duplicate_or_multiline_titles(self):
        for titles in (['Only one'], ['Same'] * 5,
                       ['One', 'Two', 'Three', 'Four', '  '],
                       ['One', 'Two', 'Three', 'Four', 'Line\nbreak']):
            with self.subTest(titles=titles), self.assertRaises(GenerationError):
                validate_copy(dict(posting_copy(), titles=titles))
