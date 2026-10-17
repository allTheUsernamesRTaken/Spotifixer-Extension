"""Actual40class phone model, dense HMM and existing capture lifecycle."""
import json
from pathlib import Path
import tempfile
from time import time
import unittest
import numpy as np
import torch
from data import HERE,sha256,atomic_json
from phone_model import PhoneAcoustic,PhoneStream
from serve_stream import StreamingManager,load_checkpoint,load_phone_tracker_factory
from test_phone_alignment import statistics


class DensePhoneSessionContracts(unittest.TestCase):
    def test_checkpoint_statistics_and_received_seek_pause_expiry_share_one_lifecycle(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);state=root/'helper';state.mkdir();checkpoint=root/'input.pt'
            model=PhoneAcoustic(seed=4)
            stats={**statistics(),'prepared_manifest_sha256':'fixture','audit_sha256':'fixture','class_counts':[1]*40}
            contract={'architecture':'mel_phone_frame_ce','output0_semantics':'annotated_silence_NOT_CTC_blank',
                'sources':{n:sha256(HERE/n) for n in ('model.py','incremental_model.py','mel_model.py','phone_model.py','nus48e.py')},
                'prepared_manifest_sha256':'fixture','activity_audit_sha256':'fixture','class_counts':[1]*40,'class_weights':[1.]*40}
            torch.save({'step':12,'model':model.state_dict(),'contract':contract},checkpoint)
            statsfile=root/'stats.json';atomic_json(statsfile,stats)
            loaded,stream_factory,digest,step=load_checkpoint(checkpoint,state)
            self.assertIs(stream_factory,PhoneStream);self.assertEqual(step,12)
            dictionary={'same':[['S','EY1','M']],'day':[['D','EY1']],'different':[['D','IH1','F','ER0','AH0','N','T']]}
            tracker_factory=load_phone_tracker_factory(statsfile,state,loaded.training_contract,dictionary)
            manager=StreamingManager(state,loaded,digest,time()+60,stream_factory,tracker_factory)
            result=manager.create({'key':'song','duration':120.},['same day','same day','different'])
            capture=manager.get(result['id']);session=capture.session
            packet=np.random.default_rng(4).integers(-1000,1000,3840,dtype='<i2').tobytes()
            first=capture.accept(packet,0,.24,False)
            self.assertEqual(session.stream.pending.shape[1],40);self.assertIsNone(first['timings'])
            self.assertTrue((capture.directory/'tracker-provenance.json').exists())
            old_mass=session.tracker.main.mass.copy()
            with self.assertRaises(ValueError):session.accept(packet,0,.48)
            np.testing.assert_array_equal(old_mass,session.tracker.main.mass)
            session.control('seek',40.)
            self.assertIsNone(session.stream.state);self.assertFalse(session.tracker.history);self.assertFalse(session.tracker.localized)
            seek=capture.accept(packet,1,40.24,False)
            self.assertAlmostEqual(seek['prediction']['latest_acoustic_time'],40.2125)
            self.assertAlmostEqual(seek['prediction']['audio_endpoint'],40.24)
            paused=capture.accept(packet,2,40.24,True);self.assertIsNone(paused['prediction'])
            resumed=capture.accept(packet,3,40.48,False);self.assertEqual(resumed['last_reset'],'resume')
            ended=manager.finish(result['id']);self.assertIsNone(ended['line_index']);self.assertFalse((state/'cache').exists())
            self.assertEqual(len((capture.directory/'events.jsonl').read_text().splitlines()),4)
            wrong={**contract,'class_counts':[2]*40}
            with self.assertRaisesRegex(ValueError,'training data'):load_phone_tracker_factory(statsfile,state,wrong,dictionary)


if __name__=='__main__':unittest.main()
