import unittest
from argparse import Namespace
import json
from pathlib import Path
import tempfile
from time import time
import wave
import numpy as np
import torch
from phone_onset_hmm import OnsetPhoneGraph,OnsetPhoneTracker,OnsetHmmStream
from phone_onset_model import PhoneOnsetEventAcoustic
from test_phone_alignment import statistics
from data import HERE,atomic_json,sha256
from replay_phone import replay
from phone_onset_model import PhoneOnsetAcoustic


class LearnedOnsetHmmContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def graph(self):return OnsetPhoneGraph([1,1],[0,1],2,np.full(40,.8))

    def test_every_transition_row_normalizes_including_voice_and_onset_extremes(self):
        graph=self.graph()
        for onset in (0.,.2,1.):
            for voice in (0.,.7,1.):
                loop,advance,skip=map(np.exp,graph.transition_logs(onset,voice))
                outgoing=loop+np.r_[advance[1:],0.]+np.r_[skip[2:],0.,0.]
                np.testing.assert_allclose(outgoing,np.ones(5),atol=1e-15,rtol=0)

    def test_dense_frame_paths_match_independent_enumeration_with_repeated_phones(self):
        graph=self.graph();lp=torch.tensor(np.random.default_rng(11).normal(size=(4,40)),dtype=torch.float64).log_softmax(-1).numpy()
        boundaries=[.2,.8,.4,.1];voices=[.9,.8,.7,.2];expected=np.array([1.,0.,0.,0.,0.])
        for row,boundary,voice in zip(lp,boundaries,voices):
            updated=np.zeros(5)
            for position,mass in enumerate(expected):
                if position==4:options=[(position,1.)]
                elif position%2==0:options=[(position,1-voice*boundary),(position+1,voice*boundary)]
                elif position==3:options=[(position,voice),(position+1,1-voice)]
                else:options=[(position,voice*(1-boundary)),(position+1,1-voice),(position+2,voice*boundary)]
                for destination,probability in options:updated[destination]+=mass*probability*np.exp(row[graph.labels[destination]])
            expected=updated;graph.step(row,boundary,voice)
        np.testing.assert_allclose(np.exp(graph.mass+graph.score),expected,atol=1e-15,rtol=1e-12)

    def test_no_new_onset_still_matches_held_phone_and_actual_silence_ends_line(self):
        def distribution(labels):
            values=np.full((len(labels),40),-20.);values[np.arange(len(labels)),labels]=0.
            return values-np.logaddexp.reduce(values,axis=1,keepdims=True)
        tracker=OnsetPhoneTracker([1],[0],1,statistics())
        prediction=tracker.accept(distribution([1]*125),np.ones(125),np.arange(125)*.02+.0125,2.5,np.r_[1.,np.zeros(124)])
        self.assertEqual(prediction['line_index'],0)
        prediction=tracker.accept(distribution([0]*30),np.zeros(30),np.arange(125,155)*.02+.0125,3.1,np.zeros(30))
        self.assertIsNone(prediction['line_index'])
        tracker.reset(seeking=True);self.assertEqual(tracker.last_phone,-1e6)
        with self.assertRaisesRegex(ValueError,'chronology'):
            tracker.accept(distribution([1]),np.ones(1),np.array([2.]),1.,np.array([.5]))

    def test_stream_aligns_same_pass_dense_and_onset_heads_without_future_frames(self):
        model=PhoneOnsetEventAcoustic([1.]*40,12.,9).eval();pcm=np.random.default_rng(9).normal(0,.02,16013).astype(np.float32)
        def run(values,size):
            stream=OnsetHmmStream(model);parts=[];times=[];onsets=[]
            for first in range(0,len(values),size):
                dense,voice,t=stream.accept(values[first:first+size]);parts.append(dense);times.append(t);onsets.append(stream.last_onset_probability)
            return torch.cat(parts),torch.cat(times),torch.cat(onsets)
        a,at,ao=run(pcm,3840);b,bt,bo=run(pcm,997)
        torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-5);torch.testing.assert_close(at,bt,atol=0,rtol=0)
        torch.testing.assert_close(ao,bo,atol=3e-6,rtol=3e-5)
        prefix,pt,po=run(pcm[:9000],997);torch.testing.assert_close(prefix,a[:len(prefix)],atol=3e-5,rtol=3e-5)
        torch.testing.assert_close(po,ao[:len(po)],atol=3e-6,rtol=3e-5)
        self.assertLessEqual(float(pt[-1])+.0125,9000/16000)

    def test_actual_learned_and_fixed_replays_receive_identical_acoustics_and_onsets(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);audio=root/'audio.wav'
            with wave.open(str(audio),'wb') as handle:
                handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000)
                handle.writeframes(np.zeros(4444,dtype='<i2').tobytes())
            lyrics=root/'lyrics.txt';lyrics.write_text('a\n')
            stats={**statistics(),'prepared_manifest_sha256':'fixture','audit_sha256':'fixture','class_counts':[1]*40};atomic_json(root/'stats.json',stats)
            base={'prepared_manifest_sha256':'fixture','activity_audit_sha256':'fixture','class_counts':[1]*40,'class_weights':[1.]*40}
            contract={'architecture':'mel_phone_frame_onset_events','event_output0':'no_new_phone_onset_NOT_silence_NOT_CTC_repeat_blank',
                'parent_contract':base,'onset_statistics':{'positive_weight':12.},
                'sources':{name:sha256(HERE/name) for name in ('phone_onset_model.py','phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py')}}
            checkpoint=root/'checkpoint.pt';torch.save({'step':0,'contract':contract,'model':PhoneOnsetAcoustic(7).state_dict()},checkpoint)
            predictions=[]
            for mode in ('learned','fixed'):
                args=Namespace(audio=audio,lyrics=lyrics,checkpoint=checkpoint,statistics=root/'stats.json',output=root/mode,
                    deadline=time()+30,device='cpu',max_seconds=None,save_emissions=True,onset_hmm=mode)
                replay(args,dictionary={'a':[['AA1']]})
                meta=json.loads((args.output/'run.json').read_text());self.assertEqual(meta['onset_hmm_mode'],mode)
                with np.load(args.output/'emissions.npz') as saved:predictions.append({key:saved[key].copy() for key in ('log_probs','voice','times','onset_probability')})
            for key in predictions[0]:np.testing.assert_array_equal(predictions[0][key],predictions[1][key])


if __name__=='__main__':unittest.main()
