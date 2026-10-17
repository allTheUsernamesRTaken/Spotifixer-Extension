"""Frozen emissions preserve packet chronology and expose separate tracker gates."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
from time import time
import unittest
import numpy as np
from data import atomic_json,sha256
from evaluate import validate_events
from retrack import retrack
from test_tracker import observation


class RetrackContracts(unittest.TestCase):
    def test_gate_ablation_keeps_received_inputs_and_measured_acoustic_costs(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);source=root/'source';source.mkdir();lyrics=root/'lyrics.txt';lyrics.write_text('a\n')
            frames=np.asarray([observation(0)]+[observation(2)]*11+[observation(0)]*12,dtype=np.float32)
            times=(np.arange(24)+.5)*.02;voice=np.r_[np.full(12,.9),np.zeros(12)].astype(np.float32)
            np.savez_compressed(source/'emissions.npz',log_probs=frames,voice=voice,times=times,packet_frame_ends=np.array([12,24]))
            events=[{'sequence':i,'prefix_end':(i+1)*.24,'window_start':0.,'window_end':(i+1)*.24,
                'inference_start':(i+1)*.24,'inference_seconds':.01,'preprocess_seconds':.002,
                'service_seconds':.02,'queue_seconds':0.,'available_at':(i+1)*.24+.02,'line_index':None} for i in range(2)]
            (source/'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
            run={'status':'complete','emissions_sha256':sha256(source/'emissions.npz'),'events_sha256':sha256(source/'events.jsonl'),
                'lyrics':str(lyrics),'lyrics_sha256':sha256(lyrics),'audio_info':{'duration_seconds':.48},'readiness_seconds':.03}
            atomic_json(source/'run.json',run)
            snapshots=[]
            for index,threshold in enumerate((.6,1.)):
                output=root/f'output{index}'
                retrack(Namespace(replay=source,output=output,deadline=time()+30,line_mass=.95,voice_probability=threshold,lexical_probability=.2))
                received=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
                validate_events(received,.48,1);snapshots.append(received)
                self.assertEqual([e['prefix_end'] for e in received],[.24,.48])
                self.assertTrue(all(e['inference_seconds']==.01 and e['preprocess_seconds']==.002 for e in received))
                metadata=json.loads((output/'run.json').read_text())
                self.assertIn('frozen received emissions',metadata['mode'])
                self.assertNotIn('emissions_sha256',metadata)
                self.assertEqual(metadata['emission_source_sha256'],run['emissions_sha256'])
            self.assertEqual(snapshots[0][0]['line_index'],0)
            self.assertIsNone(snapshots[1][0]['line_index'])
            self.assertTrue(snapshots[0][0]['display_gates']['recent_voice'])
            self.assertFalse(snapshots[1][0]['display_gates']['recent_voice'])
            self.assertEqual(sha256(source/'emissions.npz'),run['emissions_sha256'])
            with (source/'emissions.npz').open('ab') as handle:handle.write(b'tampered')
            with self.assertRaisesRegex(ValueError,'hash-matched'):
                retrack(Namespace(replay=source,output=root/'rejected',deadline=time()+30))
            self.assertFalse((root/'rejected').exists())


if __name__=='__main__':unittest.main()
