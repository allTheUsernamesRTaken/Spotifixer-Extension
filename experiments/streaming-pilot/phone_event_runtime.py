"""One optional phone-onset event per received frame; repeats do not collapse.

Blank/event0 stays at the current supplied-lyric position. A sound advances one
phone, including an identical adjacent sound. No learned duration prior or CTC
phone self-loop is applied. Line display retains the last emitted line and uses
the existing voice/recent-phone/repeated-occurrence gates.
"""
import numpy as np
import torch
from phone_alignment import PhoneTracker,Config
from phone_onset_model import event_log_probs
from incremental_model import IncrementalStream
from model import PACKET,RECEPTIVE,STRIDE,SAMPLE_RATE


class PhoneEventStream(IncrementalStream):
    """Same cached acoustic pass supplies events and dense ongoing-phone evidence."""
    def __init__(self,model,device='cpu'):super().__init__(model,device,right_context=0.)

    def reset(self):
        super().reset();self.pending=torch.empty(0,40);self.pending_dense=torch.empty(0,40)
        self.last_dense_log_probs=torch.empty(0,40)

    @property
    def retained_elements(self):return super().retained_elements+self.pending_dense.numel()+self.last_dense_log_probs.numel()

    def accept(self,packet):
        packet=torch.as_tensor(packet,dtype=torch.float32).cpu()
        if packet.ndim!=1 or not 0<len(packet)<=PACKET or not torch.isfinite(packet).all() or packet.abs().max()>1.001:
            raise ValueError('Expected finite normalized received mono PCM,1–3840samples')
        with torch.inference_mode():
            dense,onset,voice,self.state=self.model.forward_onset_chunk(packet[None].to(self.device),self.state)
            events=event_log_probs(dense,onset,self.model.event_class_weights,self.model.positive_weight)
            self.pending=torch.cat((self.pending,events[0].log_softmax(-1).cpu()))
            self.pending_dense=torch.cat((self.pending_dense,dense[0].log_softmax(-1).cpu()))
            self.pending_voice=torch.cat((self.pending_voice,voice[0].sigmoid().cpu()))
        self.received+=len(packet);self.generated+=dense.shape[1]
        ready=max(0,(self.received-RECEPTIVE)//STRIDE+1);count=ready-self.emitted
        if not 0<=count<=len(self.pending) or len(self.pending_dense)!=len(self.pending):raise ValueError('Onset/evidence frame clocks differ')
        times=(torch.arange(self.emitted,ready,dtype=torch.float64)*STRIDE+RECEPTIVE/2)/SAMPLE_RATE
        result=self.pending[:count],self.pending_voice[:count],times
        self.last_dense_log_probs=self.pending_dense[:count].clone()
        self.pending=self.pending[count:].clone();self.pending_voice=self.pending_voice[count:].clone();self.pending_dense=self.pending_dense[count:].clone()
        self.emitted=ready;return result


class PhoneEventGraph:
    def __init__(self,tokens,line_ids,line_count,search=False,local_line=None):
        if (not tokens or len(tokens)!=len(line_ids) or min(tokens)<=0 or max(tokens)>=40
                or min(line_ids)<0 or max(line_ids)>=line_count):raise ValueError('Invalid supplied onset-phone graph')
        self.labels=np.r_[0,tokens].astype(np.int64);self.lines=np.r_[-1,line_ids].astype(np.int64)
        self.line_count=line_count;self.mass=np.full(len(tokens)+1,-np.inf);self.score=0.;self.count=0
        if search or local_line is not None:
            positions=np.arange(len(tokens))
            if local_line is not None:positions=positions[np.asarray(line_ids)==local_line]
            if not len(positions):raise ValueError('No supplied phone-onset recovery position')
            self.mass[positions]=-np.log(len(positions))
        else:self.mass[0]=0.

    def step(self,log_probs):
        values=self.mass+log_probs[0]
        advance=np.r_[-np.inf,self.mass[:-1]+log_probs[self.labels[1:]]]
        values=np.logaddexp(values,advance);normalizer=float(np.logaddexp.reduce(values))
        self.mass=values-normalizer;self.score+=normalizer;self.count+=1

    def posterior(self):
        values=np.full(self.line_count+1,-np.inf);np.logaddexp.at(values,self.lines+1,self.mass)
        return np.exp(values)


class PhoneEventTracker(PhoneTracker):
    def __init__(self,tokens,line_ids,line_count,config=Config(prior_power=0.),class_weights=None):
        if config.prior_power!=0:raise ValueError('Phone events require identity emissions')
        self.tokens=list(tokens);self.line_ids=list(line_ids);self.line_count=line_count;self.config=config
        signatures=[tuple(token for token,line in zip(tokens,line_ids) if line==index) for index in range(line_count)]
        self.duplicates={index for index,signature in enumerate(signatures) if signatures.count(signature)>1}
        self.dense_weights=np.ones(40) if class_weights is None else np.asarray(class_weights,dtype=np.float64)
        if self.dense_weights.shape!=(40,) or not np.isfinite(self.dense_weights).all() or np.any(self.dense_weights<=0):raise ValueError('Invalid dense evidence CE weights')
        self.weights=np.ones(40);self.prior=np.full(40,1/40);self.reset()

    def graph(self,search=False,local_line=None):return PhoneEventGraph(self.tokens,self.line_ids,self.line_count,search,local_line)

    def reset(self,seeking=False):
        super().reset(seeking);self.last_dense_match=-1e6

    def accept(self,log_probs,voice,times,endpoint,dense_log_probs=None):
        if dense_log_probs is not None:
            evidence=np.array(dense_log_probs,dtype=np.float64,copy=True)
            if (evidence.shape!=(len(times),40) or not np.isfinite(evidence).all()
                    or len(evidence) and np.max(np.abs(np.logaddexp.reduce(evidence,axis=1)))>1e-4):
                raise ValueError('Invalid same-frame dense phone evidence')
            evidence-=np.log(self.dense_weights);evidence-=np.logaddexp.reduce(evidence,axis=1,keepdims=True)
        result=super().accept(log_probs,voice,times,endpoint)
        if dense_log_probs is not None:
            # Only evidence for the current received-prefix position can renew
            # its acoustic match. It may support a held phone without an onset.
            state=int(self.main.mass.argmax());label=self.main.labels[state]
            if label:
                matched=np.flatnonzero(np.exp(evidence[:,label])>=self.config.phone_probability)
                if len(matched):self.last_dense_match=max(self.last_dense_match,float(np.asarray(times)[matched[-1]]))
            self.last_phone=self.last_dense_match
            mass=self.main.posterior();best=int(mass.argmax())
            if (best>0 and best-1 not in self.duplicates and mass[best]>=.99
                    and endpoint-self.last_phone<=1.2 and endpoint-self.last_voice<=self.config.voice_hold):self.localized=True
            gates={'line_mass':bool(best>0 and mass[best]>=self.config.line_mass),
                'recent_phone':bool(endpoint-self.last_phone<=1.2),'recent_voice':bool(endpoint-self.last_voice<=self.config.voice_hold),
                'distinct_occurrence':bool(self.localized or best-1 not in self.duplicates)}
            result.update(line_index=best-1 if all(gates.values()) else None,display_gates=gates,
                phone_age_seconds=min(1e6,endpoint-self.last_phone),phone_evidence='same-frame dense posterior after undoing CE weights; onset probabilities only advance position')
        result['rolling_event_log_likelihood']=result.pop('rolling_match_log_ratio')
        result['reason']='received_phone_onset_events' if result['line_index'] is not None else 'abstain_uncertain_onset_or_voice'
        return result
