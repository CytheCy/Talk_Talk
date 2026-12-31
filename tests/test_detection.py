import unittest
import numpy as np
from auk_local.detection import DetectionSettings, refine_events
from auk_local.detection_worker import review_message
from auk_local.pipeline import CATEGORIES


def window(start=0, end=.975, category='Coughing', score=.9, speech=0):
    scores = dict.fromkeys(map(str,CATEGORIES.values()),0.)
    scores[str(CATEGORIES[category])] = score
    return dict(start=start,end=end,scores=scores,speech=speech)


class BoundaryTests(unittest.TestCase):
    def settings(self, **kwargs):
        return DetectionSettings(categories=['Coughing'], **kwargs)

    def detect(self, energy, windows, settings=None):
        return refine_events(windows,energy,np.tile([.08,.15],(len(energy)+1)//2)[:len(energy)],len(energy)*.01,'source',settings or self.settings())

    def test_silence_has_no_events_despite_model_score(self):
        self.assertEqual(self.detect(np.zeros(200),[window()]),[])

    def test_quiet_transient_in_loud_recording_is_review_only(self):
        energy = np.full(1000, .1)
        energy[200:330] = .0005
        energy[270:290] = .005
        windows = [window(2, 2.975), window(2.24, 3.215)]
        settings = self.settings(auto_select=True)
        event, = self.detect(energy, windows, settings)
        self.assertAlmostEqual(event.start, 2.66)
        self.assertAlmostEqual(event.end, 2.94)
        self.assertFalse(event.enabled)
        self.assertTrue(event.requires_review)
        self.assertFalse(event.speech_overlap)

        windows.append(window(2.88, 3.855, score=0, speech=.8))
        event, = self.detect(energy, windows, settings)
        self.assertTrue(event.speech_overlap)
        self.assertEqual(event.action, 'Keep')

    def test_quiet_recovery_requires_contrast_score_and_duration(self):
        energy = np.full(1000, .1)
        energy[200:300] = .0005
        self.assertEqual(self.detect(energy, [window(2, 2.975)]), [])
        energy[280:283] = .005
        self.assertEqual(self.detect(energy, [window(2, 2.975)]), [])
        energy[280:295] = .005
        self.assertEqual(self.detect(energy, [window(2, 2.975, score=.3)]), [])

    def test_overlapping_windows_merge_and_preserve_nearby_transients(self):
        energy=np.zeros(200)
        energy[20:35]=.4
        energy[55:70]=.5
        events=self.detect(energy,[window(),window(.24,1.215)])
        self.assertEqual(len(events),2)
        self.assertAlmostEqual(events[0].start,.16)
        self.assertLess(events[0].end,events[1].start)
        self.assertFalse(events[0].enabled)

    def test_speech_protected_and_ambiguous(self):
        energy=np.zeros(200);energy[40:65]=.3
        events=self.detect(energy,[window(speech=.8),window(.24,1.215,speech=.7)],self.settings(auto_select=True))
        self.assertTrue(events[0].speech_overlap)
        self.assertEqual(events[0].action,'Keep')
        self.assertTrue(events[0].requires_review)
        self.assertFalse(events[0].enabled)

    def test_thresholds_and_auto_select(self):
        energy=np.zeros(200);energy[40:65]=.3
        windows=[window(score=.9),window(.24,1.215,score=.9)]
        self.assertTrue(self.detect(energy,windows,self.settings(auto_select=True))[0].enabled)
        settings=self.settings();settings.thresholds['Coughing']=.95
        self.assertEqual(self.detect(energy,windows,settings),[])

    def test_breathing_off_and_competing_labels_reviewed(self):
        self.assertNotIn('Breathing',DetectionSettings().categories)
        energy=np.zeros(200);energy[40:65]=.3
        a=window();b=window(.24,1.215)
        a['scores']['45']=.85;b['scores']['45']=.85
        settings=DetectionSettings(categories=['Coughing','Sniffing'],auto_select=True)
        events=self.detect(energy,[a,b],settings)
        self.assertEqual(len(events),1)
        self.assertTrue(events[0].requires_review)
        self.assertFalse(events[0].enabled)

    def test_review_message_mentions_excluded_breathing_only_with_evidence(self):
        settings = DetectionSettings()
        windows = [window(category='Breathing', score=.2)]
        self.assertNotIn('Breathing', review_message(0, windows, settings))
        settings.sensitivity = 2
        self.assertIn('Enable Breathing', review_message(1, windows, settings))
        settings.categories.append('Breathing')
        self.assertNotIn('Enable Breathing', review_message(0, windows, settings))

    def test_padding_clamped_and_minimum_duration(self):
        energy=np.zeros(100);energy[:15]=.3
        events=self.detect(energy,[window()],self.settings(padding=.5))
        self.assertEqual(events[0].start,0)
        self.assertLessEqual(events[0].end,1.)
        self.assertEqual(self.detect(energy,[window()],self.settings(minimum_duration=.5)),[])
