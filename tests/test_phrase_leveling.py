import unittest
from tests import test_leveling
from auk_local.edit_plan import compile_plan
from auk_local.leveling import *
from auk_local.phrase_leveling import phrase_spans
from unittest.mock import patch
import soundfile as sf
import numpy as np

class PhraseTests(unittest.TestCase):
    setUp=test_leveling.LevelingTests.setUp
    fixture=test_leveling.LevelingTests.fixture
    run_render=test_leveling.LevelingTests.run_render
    # Reuse fixture only; inherited tests also exercise backward compatibility.
    def test_punctuation_needs_pause(self):
        words=[dict(start=0,end=1,text='One.'),dict(start=1.02,end=2,text='two'),dict(start=2.2,end=3,text='three')]
        self.assertEqual(phrase_spans([(0,3,1)],words),[(0,3)])
        words[1]['text']='two.'
        self.assertEqual(len(phrase_spans([(0,3,1)],words)),2)
    def test_phrase_timing_protection_bounds_and_improvement(self):
        source,vad=self.fixture(channels=2)
        r=self.run_render(source,vad,method='Phrase-Aware Leveling')
        self.assertEqual(r['sample_count'],source['sample_count'])
        self.assertLess(r['output_measurements']['speech_variation_db'],r['input_measurements']['speech_variation_db'])
        self.assertFalse(r['quality_comparison']['critical_failures'])
        self.assertLessEqual(r['quality_comparison']['reduced_sound_max_gain_db'],.02)
        self.assertLessEqual(r['quality_comparison']['maximum_applied_gain_db'],9.02)
        x,_=sf.read(source['path']);y,_=sf.read(r['path']);valid=np.abs(x[:,0])>1e-7
        np.testing.assert_allclose(y[valid,1]/y[valid,0],x[valid,1]/x[valid,0],rtol=1e-5)
    def test_no_leveling_byte_exact_even_hot_input(self):
        source,vad=self.fixture();r=self.run_render(source,vad,method='No Leveling')
        self.assertEqual(Path(source['path']).read_bytes(),Path(r['path']).read_bytes())
    def test_whisper_short_uncertain_never_boosted(self):
        source,vad=self.fixture(seconds=2);x,rate=sf.read(source['path']);x*=.001
        sf.write(self.root/'whisper.wav',x,rate,subtype='FLOAT')
        from auk_local.audio_editing import render as edit
        source=edit(compile_plan(audio_info(self.root/'whisper.wav'),[]),self.root/'quiet')
        vad=dict(source_id=source['source_hash'],frames=[[0,2,1]])
        r=self.run_render(source,vad,method='Phrase-Aware Leveling')
        self.assertLessEqual(r['quality_comparison']['maximum_applied_gain_db'],.02)
    def test_authorization_and_selection(self):
        with self.assertRaises(ValueError):Settings(method='Automatic Selection').validate()
        source,vad=self.fixture(seconds=3)
        r=self.run_render(source,vad,method='Automatic Selection',authorized_methods=['No Leveling'])
        self.assertEqual(r['selected_algorithm'],'No Leveling');self.assertEqual(len(r['selection_attempts']),1)
        self.assertEqual(fingerprint(source['path']),fingerprint(r['path']))
    def test_guard_critical_and_warnings(self):
        source,vad=self.fixture(seconds=3);speech,protected,_=regions(source,vad);before=measure(source['path'],speech)
        x,rate=sf.read(source['path']);sf.write(self.root/'boost.wav',x*10,rate,subtype='FLOAT');after=measure(self.root/'boost.wav',speech)
        guard=validation_guard(source['path'],self.root/'boost.wav',before,after,Settings(speech_gain_db=6),speech,[(0,3)],{},None)
        self.assertIn('Excessive amplification',guard['critical_failures']);self.assertIn('Protected reductions amplified',guard['critical_failures'])
    def test_analysis_excludes_reductions(self):
        source,vad=self.fixture();speech,protected,_=regions(source,vad);spans=analysis_regions(source,speech,protected)
        self.assertTrue(all(not(a<12.5 and b>12) for a,b,_ in spans))
    def test_preview_with_untimed_transcript_words(self):
        source,vad=self.fixture(seconds=3)
        path=Path(source['transcript_path']);transcript=json.loads(path.read_text())
        transcript['words'] += [dict(text='untimed',start=None,end=None,uncertain=True),
                                dict(text='partial',start=1,end=None),
                                dict(text='missing'),dict(text='empty',start=2,end=2)]
        path.write_text(json.dumps(transcript))
        speech,protected,_=regions(source,vad)
        self.assertEqual(analysis_regions(source,speech,protected),[(0,3,1)])
        fallback,_,_=regions(source)
        self.assertEqual(fallback,[(0,3,1)])
        self.assertEqual(phrase_spans(speech,transcript['words']),[(0,3)])
        for method in ('Existing Dynamic Normalization','Phrase-Aware Leveling'):
            with self.subTest(method=method):
                result=render(source,self.root/'preview',Settings(method=method),vad,preview=True)
                self.assertTrue(Path(result['path']).exists())
                self.assertEqual(result['sample_count'],source['sample_count'])
                self.assertFalse(result['quality_comparison']['critical_failures'])
        self.assertEqual(json.loads(path.read_text()),transcript)
    def test_all_untimed_words_use_vad_without_inventing_word_intervals(self):
        source,vad=self.fixture(seconds=3)
        path=Path(source['transcript_path']);transcript=json.loads(path.read_text())
        transcript['words']=[dict(text='untimed',start=None,end=None)]
        path.write_text(json.dumps(transcript))
        speech,protected,_=regions(source,vad)
        self.assertEqual(analysis_regions(source,speech,protected),[(0,3,1)])
        self.assertEqual(regions(source)[0],[])
        result=render(source,self.root/'preview',Settings(method='Phrase-Aware Leveling'),vad,preview=True)
        self.assertEqual(result['sample_count'],source['sample_count'])
        self.assertFalse(result['quality_comparison']['critical_failures'])
    def test_phrase_cancel_and_disk_failure_cleanup(self):
        from threading import Event
        from auk_local.cancellation import CancelledError
        source,vad=self.fixture();flag=Event()
        def progress(value):
            if value['progress']>=.2:flag.set()
        with self.assertRaises(CancelledError):render(source,self.root/'cancelled',Settings(method='Phrase-Aware Leveling'),vad,flag,progress)
        self.assertFalse(list((self.root/'cancelled').glob('leveled-*')))
        self.assertFalse(list((self.root/'cancelled').glob('.leveling-*')))
    def test_no_leveling_hot_audio_stays_byte_exact(self):
        source,vad=self.fixture(seconds=2);x,rate=sf.read(source['path']);sf.write(self.root/'hot.wav',x*100,rate,subtype='FLOAT')
        from auk_local.audio_editing import render as edit
        source=edit(compile_plan(audio_info(self.root/'hot.wav'),[]),self.root/'hot-edit')
        result=self.run_render(source,None,method='No Leveling')
        self.assertEqual(fingerprint(source['path']),fingerprint(result['path']))
    def test_phrase_preview_invalidates_on_word_timing(self):
        source,vad=self.fixture(seconds=3);s=Settings(method='Phrase-Aware Leveling')
        first=render(source,self.root/'preview',s,vad,preview=True)
        transcript=json.loads(Path(source['transcript_path']).read_text());transcript['words'][0]['end']=1
        Path(source['transcript_path']).write_text(json.dumps(transcript))
        second=render(source,self.root/'preview',s,vad,preview=True)
        self.assertNotEqual(first['cache_key'],second['cache_key'])
    def test_critical_fallback_with_undefined_variation(self):
        source,vad=self.fixture(seconds=2,silent=True)
        with patch('auk_local.leveling.validation_guard',return_value=dict(critical_failures=['Injected safety failure'],validation_warnings=[])):
            result=self.run_render(source,vad,method='Phrase-Aware Leveling',fallback='retain-edited')
        self.assertIsNotNone(result['fallback']);self.assertEqual(fingerprint(source['path']),fingerprint(result['path']))
    def test_automatic_rejects_all_unsafe_candidates(self):
        source,vad=self.fixture(seconds=2)
        original=validation_guard
        def guard(*args,**kwargs):
            result=original(*args,**kwargs)
            if args[4].method!='No Leveling':result['critical_failures'].append('Injected safety failure')
            return result
        with patch('auk_local.leveling.validation_guard',side_effect=guard):
            result=self.run_render(source,vad,method='Automatic Selection',authorized_methods=['Phrase-Aware Leveling'])
        self.assertEqual(result['selected_algorithm'],'No Leveling')
        self.assertFalse(result['selection_attempts'][0]['accepted'])
        self.assertEqual(fingerprint(source['path']),fingerprint(result['path']))
    def test_experimental_settings_validation(self):
        for values in (dict(target_speech_db=float('nan')),dict(phrase_amplification_db=25),dict(phrase_attenuation_db=-1),dict(transition_seconds=0),dict(minimum_phrase_seconds=0),dict(natural_emphasis=2),dict(authorized_methods=['Unknown'])):
            with self.subTest(values=values),self.assertRaises(ValueError):Settings(**values).validate()
