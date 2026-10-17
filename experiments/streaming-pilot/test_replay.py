"""Partial capture packets and actual immutable-checkpoint CPU replay contract."""
from argparse import Namespace
import io
import json
from pathlib import Path
import tempfile
from time import time
import unittest
import wave
import numpy as np
import torch
from data import sha256
from incremental_model import IncrementalAcoustic
from model import PACKET
from replay import received_packets,replay
from evaluate import validate_events
from prepare_regression import received_pcm16


def wave_file(path,samples):
    with wave.open(str(path),'wb') as handle:
        handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000);handle.writeframes(samples.tobytes())


class ReplayContracts(unittest.TestCase):
    def test_native_resampling_does_not_read_a_future_packet(self):
        with tempfile.TemporaryDirectory() as name:
            directory=Path(name);prefix=np.arange(10584,dtype='<i2')
            results=[]
            for suffix in (0,24000):
                path=directory/f'{suffix}.wav'
                with wave.open(str(path),'wb') as handle:
                    handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(44100)
                    handle.writeframes(np.r_[prefix,np.full(10584,suffix,dtype='<i2')].astype('<i2').tobytes())
                with wave.open(str(path)) as handle:results.append(list(received_pcm16(handle)))
            self.assertEqual([len(p) for p in results[0]],[3840,3840])
            np.testing.assert_array_equal(results[0][0],results[1][0])
            self.assertFalse(np.array_equal(results[0][1],results[1][1]))

    def test_final_tail_and_explicit_limit_preserve_exact_received_samples(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'audio.wav';samples=np.arange(PACKET*2+123,dtype='<i2');wave_file(path,samples)
            with wave.open(str(path)) as handle:parts=list(received_packets(handle,'incremental'))
            self.assertEqual([len(raw)//2 for raw in parts],[PACKET,PACKET,123])
            self.assertEqual(b''.join(parts),samples.tobytes())
            with wave.open(str(path)) as handle:legacy=list(received_packets(handle,'windowed'))
            self.assertEqual([len(raw)//2 for raw in legacy],[PACKET,PACKET])
            with wave.open(str(path)) as handle:limited=list(received_packets(handle,'incremental',.25))
            self.assertEqual([len(raw)//2 for raw in limited],[3840,160])
            for bad in (0,-1,float('nan'),float('inf')):
                with wave.open(str(path)) as handle:
                    with self.assertRaises(ValueError):list(received_packets(handle,'incremental',bad))

    def test_cpu_replay_uses_snapshot_and_releases_actual_tail(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);checkpoint=root/'input.pt';audio=root/'audio.wav';lyrics=root/'lyrics.txt'
            model=IncrementalAcoustic(seed=3)
            torch.save({'model':model.state_dict(),'step':7,'contract':{'architecture':'incremental','initialization':'scratch'}},checkpoint)
            samples=(np.sin(np.arange(PACKET+123)/16)*3000).astype('<i2');wave_file(audio,samples)
            lyrics.write_text('take me home\n',encoding='utf-8');expected_hash=sha256(checkpoint)
            output=root/'replay';replay(Namespace(checkpoint=checkpoint,audio=audio,lyrics=lyrics,output=output,
                deadline=time()+30,max_seconds=None,right_context=None,device='cpu',save_emissions=True))
            run=json.loads((output/'run.json').read_text());events=[json.loads(s) for s in (output/'events.jsonl').read_text().splitlines()]
            self.assertEqual(run['status'],'complete');self.assertEqual(run['events'],2)
            self.assertEqual(run['received_seconds'],len(samples)/16000)
            self.assertEqual(run['checkpoint_sha256'],expected_hash);self.assertEqual(run['checkpoint_step'],7)
            self.assertEqual(run['right_context_seconds'],0);self.assertIsNone(run['peak_gpu_bytes'])
            validate_events(events,len(samples)/16000,1)
            self.assertEqual(events[-1]['prefix_end'],len(samples)/16000)
            self.assertEqual(events[-1]['window_start'],0)
            self.assertEqual(sha256(output/'emissions.npz'),run['emissions_sha256'])
            with np.load(output/'emissions.npz',allow_pickle=False) as observations:
                self.assertEqual(observations['log_probs'].shape,(len(observations['times']),29))
                self.assertEqual(observations['voice'].shape,observations['times'].shape)
                self.assertEqual(len(observations['packet_frame_ends']),len(events))
                self.assertEqual(observations['packet_frame_ends'][-1],len(observations['times']))
                left=0
                for event,right in zip(events,observations['packet_frame_ends']):
                    self.assertTrue(np.all(observations['times'][left:right]<=event['prefix_end']))
                    left=right
            checkpoint.write_bytes(b'source later changed')
            self.assertEqual(sha256(output/'checkpoint.pt'),expected_hash)


if __name__=='__main__':unittest.main()
