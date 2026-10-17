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
from phone_model import PhoneAcoustic
from replay_phone import replay
from retrack_phone import retrack
from test_phone_alignment import statistics


class PhoneReplayContracts(unittest.TestCase):
    def test_actual_cpu_model_and_tracker_include_tail_cost_and_exact_received_frames(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);audio=root/'audio.wav'
            with wave.open(str(audio),'wb') as handle:
                handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000)
                handle.writeframes(np.random.default_rng(9).integers(-1000,1000,4444,dtype='<i2').tobytes())
            lyrics=root/'lyrics.txt';lyrics.write_text('same day\n')
            stats={**statistics(),'prepared_manifest_sha256':'fixture','audit_sha256':'fixture','class_counts':[1]*40}
            atomic_json(root/'stats.json',stats)
            contract={'architecture':'mel_phone_frame_ce','output0_semantics':'annotated_silence_NOT_CTC_blank',
                'sources':{name:sha256(HERE/name) for name in ('phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py')},
                'prepared_manifest_sha256':'fixture','activity_audit_sha256':'fixture','class_counts':[1]*40,'class_weights':[1.]*40}
            checkpoint=root/'checkpoint.pt';torch.save({'step':0,'contract':contract,'model':PhoneAcoustic(3).state_dict()},checkpoint)
            args=Namespace(audio=audio,lyrics=lyrics,checkpoint=checkpoint,statistics=root/'stats.json',output=root/'replay',
                deadline=time()+30,device='cpu',max_seconds=None,save_emissions=True)
            replay(args,dictionary={'same':[['S','EY1','M']],'day':[['D','EY1']]})
            result=json.loads((args.output/'run.json').read_text());self.assertEqual(result['status'],'complete')
            self.assertEqual(result['checkpoint_sha256'],sha256(checkpoint));self.assertEqual(result['events'],2)
            events=[json.loads(r) for r in (args.output/'events.jsonl').read_text().splitlines()]
            validate_events(events,4444/16000,1);self.assertAlmostEqual(events[-1]['prefix_end'],4444/16000)
            self.assertTrue(all(e['service_seconds']>=e['inference_seconds'] for e in events))
            with np.load(args.output/'emissions.npz',allow_pickle=False) as saved:
                self.assertEqual(saved['log_probs'].shape,((4444-400)//320+1,40))
                self.assertLessEqual(saved['times'][-1]+.0125,4444/16000)
                self.assertEqual(len(saved['packet_frame_ends']),2)
            self.assertIn('NOT_CTC_blank',result['training_contract']['output0_semantics'])
            repeated=root/'retrack'
            retrack(Namespace(replay=args.output,output=repeated,deadline=time()+30,null_gate=False))
            repeated_events=[json.loads(line) for line in (repeated/'events.jsonl').read_text().splitlines()]
            self.assertEqual([e['line_index'] for e in repeated_events],[e['line_index'] for e in events])
            self.assertEqual([e['inference_seconds'] for e in repeated_events],[e['inference_seconds'] for e in events])
            validate_events(repeated_events,4444/16000,1)
            repeat_meta=json.loads((repeated/'run.json').read_text())
            self.assertIn('inherited acoustic costs',repeat_meta['mode']);self.assertNotIn('emissions_sha256',repeat_meta)
            with (args.output/'emissions.npz').open('ab') as handle:handle.write(b'changed')
            with self.assertRaisesRegex(ValueError,'mismatch'):
                retrack(Namespace(replay=args.output,output=root/'rejected',deadline=time()+30,null_gate=False))
            self.assertFalse((root/'rejected').exists())


if __name__=='__main__':unittest.main()
