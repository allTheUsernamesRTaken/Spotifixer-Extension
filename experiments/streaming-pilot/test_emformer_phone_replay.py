from argparse import Namespace
import json
from pathlib import Path
import tempfile
from time import time
import unittest
import wave
import numpy as np
import torch
from data import HERE,atomic_json,sha256
from evaluate import validate_events
from emformer_phone import EmformerPhoneAcoustic
from replay_emformer_phone import native_statistics,replay
from test_phone_alignment import statistics


class NativePhoneReplayContracts(unittest.TestCase):
    def test_native_dwell_seconds_and_source_guards(self):
        original={**statistics(),'mean_phone_duration_seconds':[.2]*40,'class_counts':[1]*40,
            'prior_policy':'fixture','prepared_manifest_sha256':'data','audit_sha256':'audit'}
        contract={'prepared_manifest_sha256':'data','activity_audit_sha256':'audit','labels':original['classes'],
            'class_counts':[1]*40,'class_weights':original['class_weights']}
        native=native_statistics(original,contract)
        np.testing.assert_allclose(native['stay_probabilities'],.8)
        self.assertEqual(native['class_prior'],original['class_prior'])
        self.assertNotIn('runtime_frame_seconds',original)
        with self.assertRaisesRegex(ValueError,'source'):native_statistics(original,{**contract,'class_counts':[2]*40})

    def test_actual_cached_encoder_received_tail_costs_and_no_reference_argument(self):
        if not (HERE/'.models/emformer-v1/receipt.json').exists():self.skipTest('Cached assets absent')
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);audio=root/'audio.wav'
            with wave.open(str(audio),'wb') as handle:
                handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000)
                handle.writeframes(np.random.default_rng(4).integers(-1000,1000,4444,dtype='<i2').tobytes())
            lyrics=root/'lyrics.txt';lyrics.write_text('same day\n')
            stats={**statistics(),'mean_phone_duration_seconds':[.2]*40,'class_counts':[1]*40,
                'prior_policy':'fixture','prepared_manifest_sha256':'fixture','audit_sha256':'fixture'}
            atomic_json(root/'stats.json',stats)
            contract={'architecture':'emformer_dense_phone','native_frame_seconds':.04,
                'output0_semantics':'human_silence_NOT_CTC_blank','labels':stats['classes'],
                'sources':{name:sha256(HERE/name) for name in ('emformer_phone.py','emformer_model.py','nus48e.py','phone_alignment.py','model.py','data.py')},
                'asset_receipt_sha256':sha256(HERE/'.models/emformer-v1/receipt.json'),
                'prepared_manifest_sha256':'fixture','activity_audit_sha256':'fixture','class_counts':[1]*40,'class_weights':[1.]*40}
            model=EmformerPhoneAcoustic(initialization='scratch');checkpoint=root/'checkpoint.pt'
            torch.save({'step':0,'contract':contract,'model':model.state_dict()},checkpoint);del model
            args=Namespace(audio=audio,lyrics=lyrics,checkpoint=checkpoint,statistics=root/'stats.json',output=root/'replay',
                deadline=time()+60,device='cpu',max_seconds=None,save_emissions=True)
            replay(args,dictionary={'same':[['S','EY1','M']],'day':[['D','EY1']]})
            run=json.loads((args.output/'run.json').read_text());self.assertEqual(run['status'],'complete')
            self.assertEqual(run['checkpoint_sha256'],sha256(checkpoint))
            events=[json.loads(row) for row in (args.output/'events.jsonl').read_text().splitlines()]
            validate_events(events,4444/16000,1);self.assertEqual(len(events),2)
            self.assertAlmostEqual(events[-1]['prefix_end'],4444/16000)
            self.assertTrue(all(e['service_seconds']>=e['inference_seconds'] for e in events))
            with np.load(args.output/'emissions.npz',allow_pickle=False) as saved:
                self.assertEqual(saved['log_probs'].shape,(4,40))
                np.testing.assert_allclose(saved['times'],[.015,.055,.095,.135])
                self.assertEqual(saved['packet_frame_ends'].tolist(),[4,4])
                self.assertGreater(run['received_seconds']-saved['times'][-1],.1)
            # Real received tail waits for further right context rather than
            # inventing centered frames or shrinking the scoring denominator.
            self.assertIsNone(events[-1]['latest_acoustic_time'])


if __name__=='__main__':unittest.main()
