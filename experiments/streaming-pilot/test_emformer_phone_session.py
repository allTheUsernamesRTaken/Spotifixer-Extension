"""Actual cached40-class encoder through experimental capture/session controls."""
import json
from pathlib import Path
import tempfile
from time import time
import unittest
import numpy as np
import torch
from data import HERE,sha256,atomic_json
from emformer_phone import EmformerPhoneAcoustic,EmformerPhoneStream
from serve_stream import StreamingManager,load_checkpoint,load_phone_tracker_factory
from test_phone_alignment import statistics


class NativePhoneSessionContracts(unittest.TestCase):
    def test_real_encoder_native_hmm_statistics_and_seek_gap_pause_replacement(self):
        if not (HERE/'.models/emformer-v1/receipt.json').exists():self.skipTest('Cached assets absent')
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);state=root/'helper';state.mkdir();checkpoint=root/'input.pt'
            model=EmformerPhoneAcoustic(initialization='scratch')
            stats={**statistics(),'mean_phone_duration_seconds':[.2]*40,'prior_policy':'fixture',
                'prepared_manifest_sha256':'fixture','audit_sha256':'fixture','class_counts':[1]*40}
            contract={'architecture':'emformer_dense_phone','native_frame_seconds':.04,
                'output0_semantics':'human_silence_NOT_CTC_blank','labels':list(stats['classes']),
                'sources':{n:sha256(HERE/n) for n in ('model.py','emformer_phone.py','emformer_model.py','nus48e.py','phone_alignment.py')},
                'asset_receipt_sha256':sha256(HERE/'.models/emformer-v1/receipt.json'),
                'prepared_manifest_sha256':'fixture','activity_audit_sha256':'fixture','class_counts':[1]*40,'class_weights':[1.]*40}
            torch.save({'step':0,'model':model.state_dict(),'contract':contract},checkpoint);del model
            atomic_json(root/'stats.json',stats)
            loaded,stream_factory,digest,step=load_checkpoint(checkpoint,state)
            self.assertIs(stream_factory,EmformerPhoneStream);self.assertEqual(step,0)
            dictionary={'same':[['S','EY1','M']],'day':[['D','EY1']],'different':[['D','IH1','F','ER0','AH0','N','T']]}
            tracker_factory=load_phone_tracker_factory(root/'stats.json',state,loaded.training_contract,dictionary)
            manager=StreamingManager(state,loaded,digest,time()+60,stream_factory,tracker_factory)
            created=manager.create({'key':'song','duration':120.},['same day','same day','different'])
            capture=manager.get(created['id']);session=capture.session
            np.testing.assert_allclose(session.tracker.stay,.8)
            provenance=json.loads((capture.directory/'tracker-provenance.json').read_text())
            self.assertEqual(provenance['native_frame_seconds'],.04)
            self.assertEqual(provenance['source_statistics_sha256'],sha256(root/'stats.json'))
            self.assertNotEqual(provenance['statistics_sha256'],provenance['source_statistics_sha256'])
            packet=np.random.default_rng(4).integers(-1000,1000,3840,dtype='<i2').tobytes()
            first=capture.accept(packet,0,.24,False)
            self.assertAlmostEqual(first['prediction']['latest_acoustic_time'],.135)
            self.assertIsNone(first['timings']);self.assertIsNotNone(session.stream.state)
            with self.assertRaises(ValueError):session.accept(packet,0,.48)
            session.control('seek',40.)
            self.assertIsNone(session.stream.state);self.assertFalse(session.tracker.history);self.assertFalse(session.tracker.localized)
            seek=capture.accept(packet,1,40.24,False)
            self.assertAlmostEqual(seek['prediction']['latest_acoustic_time'],40.135)
            gap=capture.accept(packet,4,41.24,False);self.assertEqual(gap['last_reset'],'packet_gap')
            paused=capture.accept(packet,5,41.24,True);self.assertIsNone(paused['prediction'])
            resumed=capture.accept(packet,6,41.48,False);self.assertEqual(resumed['last_reset'],'resume')
            session.expires=0;self.assertIsNone(session.summary()['line_index'])
            replaced=manager.create({'key':'next-song','duration':120.},['different'])
            self.assertNotEqual(replaced['id'],created['id'])
            with self.assertRaises(ValueError):manager.get(created['id'])
            self.assertFalse((state/'cache').exists())
            wrong={**contract,'native_frame_seconds':.02}
            # The native loader and runtime conversion must reject altered grid.
            torch.save({'step':0,'model':loaded.state_dict(),'contract':wrong},root/'wrong.pt')
            with self.assertRaisesRegex(ValueError,'semantics'):load_checkpoint(root/'wrong.pt',state)


if __name__=='__main__':unittest.main()
