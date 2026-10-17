"""Capture/session clock, discontinuity and stale-response contracts."""
import unittest
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
from mel_model import MelAcoustic
from stream_session import StreamSession


class SessionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4);cls.model=MelAcoustic(seed=9).eval()
        cls.packet=np.random.default_rng(2).integers(-3000,3000,3840,dtype=np.int16).astype('<i2').tobytes()

    def session(self):return StreamSession(self.model,['take me home','take me home','another line'],'song-one')

    def test_seek_resets_acoustics_and_global_lyric_prior_together(self):
        session=self.session()
        for index in range(4):session.accept(self.packet,index,(index+1)*.24)
        before=session.generation;session.control('seek',40.)
        self.assertGreater(session.generation,before);self.assertIsNone(session.last)
        self.assertIsNone(session.stream.state);self.assertFalse(session.tracker.history)
        result=session.accept(self.packet,4,40.24)
        fresh=self.session();fresh.sequence=4;fresh.control('seek',40.)
        expected=fresh.accept(self.packet,4,40.24)
        np.testing.assert_array_equal(session.tracker.graph.mass,fresh.tracker.graph.mass)
        self.assertEqual(result['line_index'],expected['line_index'])
        self.assertAlmostEqual(result['prediction']['audio_endpoint'],40.24)
        self.assertGreater(result['prediction']['latest_acoustic_time'],40.)
        self.assertIsNone(result['timings'])

    def test_gap_pause_resume_and_unannounced_seek_clear_position(self):
        session=self.session();session.accept(self.packet,0,.24)
        generation=session.generation
        result=session.accept(self.packet,3,1.2)
        self.assertEqual(result['last_reset'],'packet_gap');self.assertGreater(result['generation'],generation)
        self.assertEqual(session.stream.received,3840)
        session.control('pause',1.2)
        result=session.accept(self.packet,4,1.2,paused=True)
        self.assertEqual(result['status'],'paused');self.assertIsNone(result['line_index'])
        self.assertIsNone(session.stream.state)
        result=session.accept(self.packet,5,1.44)
        self.assertEqual(result['last_reset'],'resume')
        result=session.accept(self.packet,6,70.24)
        self.assertEqual(result['last_reset'],'playback_discontinuity')
        self.assertAlmostEqual(result['prediction']['audio_endpoint'],70.24)
        self.assertEqual(session.stream.received,3840)
        session.control('stop',70.24)
        with self.assertRaises(ValueError):session.accept(self.packet,7,70.48)

    def test_bad_or_old_packets_cannot_mutate_state_and_future_is_unread(self):
        session=self.session();first=session.accept(self.packet,0,.24)
        expected=session.sequence;mass=session.tracker.graph.mass.copy()
        for pcm,seq,pos in ((self.packet,0,.48),(b'x',1,.48),(self.packet*2,1,.48),
                            (self.packet,True,.48),(self.packet,1,float('nan')),(self.packet,1,.1)):
            with self.assertRaises(ValueError):session.accept(pcm,seq,pos)
            self.assertEqual(session.sequence,expected)
            np.testing.assert_array_equal(session.tracker.graph.mass,mass)
        second=self.session();second.accept(self.packet,0,.24)
        np.testing.assert_array_equal(second.tracker.graph.mass,mass)
        session.accept(self.packet,1,.48)
        second.accept(bytes(len(self.packet)),1,.48)
        self.assertEqual(first['sequence'],1)
        self.assertAlmostEqual(first['prediction']['audio_endpoint'],.24)
        self.assertEqual(first['generation'],1)

    def test_inference_error_and_missing_capture_cannot_reuse_highlight(self):
        session=self.session();session.accept(self.packet,0,.24)
        # Inject a display state; this checks expiry, not model accuracy.
        session.last['line_index']=0
        with patch('stream_session.perf_counter',return_value=perf_counter()+1):
            result=session.summary(.24)
        self.assertIsNone(result['line_index']);self.assertEqual(result['prediction']['reason'],'stale_prediction')
        result=session.summary(20.)
        self.assertIsNone(result['line_index'])
        with patch.object(session.stream,'accept',side_effect=RuntimeError('capture/inference failure')):
            with self.assertRaises(RuntimeError):session.accept(self.packet,1,.48)
        self.assertIsNone(session.summary(.48)['prediction'])
        self.assertIsNone(session.stream.state);self.assertFalse(session.tracker.history)
        self.assertEqual(session.last_reset,'processing_error')
        session.accept(self.packet,2,.72)
        self.assertAlmostEqual(session.last['audio_endpoint'],.72)


if __name__=='__main__':unittest.main()
