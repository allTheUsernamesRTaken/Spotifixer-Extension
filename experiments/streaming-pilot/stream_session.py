"""Experimental received-audio session for an incremental acoustic model.

One caller serializes packets and controls. No recordings, timestamps or future
audio are fetched. This is the opt-in experimental capture/model boundary;
completed-recording alignment remains separate.
"""
import math
from time import perf_counter
import numpy as np
from incremental_model import IncrementalStream
from model import PACKET,SAMPLE_RATE
from tracker import Config,Tracker


class StreamSession:
    def __init__(self,model,lines,track_key,*,device='cpu',config=Config(),clock_tolerance=.65,stream_factory=None,tracker_factory=None):
        if not isinstance(track_key,str) or not track_key or not 0<clock_tolerance<=1:
            raise ValueError('Invalid track identity or clock tolerance')
        self.track_key=track_key
        self.stream=(IncrementalStream(model,device,right_context=0) if stream_factory is None
                     else stream_factory(model,device))
        self.tracker=Tracker(lines,config) if tracker_factory is None else tracker_factory(lines)
        self.clock_tolerance=clock_tolerance
        self.sequence=0;self.generation=0;self.base=None;self.paused=False;self.closed=False
        self.last=None;self.last_reset='start';self.accepted_samples=0;self.expires=0.

    def _reset(self,position,reason):
        self.stream.reset();self.tracker.reset(seeking=position>.05)
        self.base=position;self.generation+=1;self.last=None;self.last_reset=reason

    @staticmethod
    def _position(position):
        if type(position) not in (int,float) or not math.isfinite(position) or not 0<=position<=1200:
            raise ValueError('Expected a finite song position')

    def control(self,action,position):
        self._position(position)
        if self.closed:raise ValueError('Session ended; create a new session for a new track')
        if action not in ('pause','resume','seek','stop'):raise ValueError('Unknown playback action')
        self._reset(position,action)
        self.paused=action=='pause';self.closed=action=='stop'
        return self.summary(position)

    def summary(self,position=None):
        prediction=dict(self.last) if self.last else None
        if prediction and (perf_counter()>self.expires or position is not None
                           and abs(prediction['audio_endpoint']-position)>self.clock_tolerance):
            prediction.update(line_index=None,reason='stale_prediction')
        return {'mode':'first-listen experimental','track_key':self.track_key,
                'generation':self.generation,'sequence':self.sequence,
                'status':'closed' if self.closed else 'paused' if self.paused else 'streaming',
                'line_index':prediction['line_index'] if prediction else None,
                'prediction':prediction,
                'position':position,'last_reset':self.last_reset,
                'received_seconds':self.accepted_samples/SAMPLE_RATE,'timings':None}

    def accept(self,pcm,sequence,position,*,paused=False):
        self._position(position)
        if self.closed:raise ValueError('Session ended; create a new session for a new track')
        if (type(sequence) is not int or sequence<self.sequence or type(paused) is not bool
                or not isinstance(pcm,bytes) or not 0<len(pcm)<=2*PACKET or len(pcm)%2):
            raise ValueError('Expected fresh ordered PCM16 packets of at most240ms')
        count=len(pcm)//2;span=count/SAMPLE_RATE;start=max(0.,position-span)
        if position+1e-6<span:raise ValueError('Packet predates song start')
        started=perf_counter();gap=sequence!=self.sequence
        self.sequence=sequence+1
        if paused:
            self._reset(position,'paused_packet');self.paused=True
            return self.summary(position)
        if self.base is None or self.paused or gap:
            self._reset(start,'resume' if self.paused else 'packet_gap' if gap else 'start')
        elif abs(self.base+(self.stream.received+count)/SAMPLE_RATE-position)>self.clock_tolerance:
            self._reset(start,'playback_discontinuity')
        self.paused=False
        values=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768
        self.last=None
        try:
            probs,voice,times=self.stream.accept(values)
            endpoint=self.base+self.stream.received/SAMPLE_RATE
            prediction=self.tracker.accept(probs.numpy(),voice.numpy(),times.numpy()+self.base,endpoint)
        except Exception:
            self._reset(position,'processing_error')
            raise
        self.accepted_samples+=count
        service=perf_counter()-started
        self.last={**prediction,'audio_endpoint':endpoint,'available_at':endpoint+service,
                   'service_seconds':service,'latest_acoustic_time':float(times[-1])+self.base if len(times) else None}
        # Two missing capture packets invalidate the display. The consumer must
        # also discard responses for an older generation/track after controls.
        self.expires=started+.48
        return self.summary(position)
