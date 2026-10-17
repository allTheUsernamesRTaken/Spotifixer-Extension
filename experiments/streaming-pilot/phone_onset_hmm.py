"""Dense acoustic evidence every frame, with learned onset/voice transitions.

Unlike the archived categorical event tracker, a no-onset frame still has to
match the current phone or actual silence. Received onset probability guides
advancement; received voice probability guides entry into instrumental gaps.
All transition rows sum to one. Graph mass remains conditional, not calibrated
correctness. No confidence threshold is fitted here.
"""
import numpy as np
import torch
from phone_alignment import PhoneGraph,PhoneTracker
from phone_event_runtime import PhoneEventStream


class OnsetHmmStream(PhoneEventStream):
    def reset(self):
        super().reset();self.last_onset_probability=torch.empty(0)

    def accept(self,packet):
        events,voice,times=super().accept(packet)
        self.last_onset_probability=-torch.expm1(events[:,0])
        return self.last_dense_log_probs,voice,times


class OnsetPhoneGraph(PhoneGraph):
    def transition_logs(self,onset,voice):
        if not np.isfinite(onset+voice) or not 0<=onset<=1 or not 0<=voice<=1:raise ValueError('Invalid received onset/voice transition')
        count=len(self.labels);loop=np.zeros(count);advance=np.zeros(count);skip=np.zeros(count)
        # Gap -> next phone only on a voiced onset. Final gap is absorbing.
        loop[::2]=1-voice*onset;loop[-1]=1.
        advance[1::2]=voice*onset
        # Current phone -> same phone, next phone or its following gap.
        loop[1::2]=voice*(1-onset);loop[-2]=voice
        advance[2::2]=1-voice;skip[3::2]=voice*onset
        def log(values):return np.log(values,out=np.full_like(values,-np.inf),where=values>0)
        return log(loop),log(advance),log(skip)

    def step(self,likelihoods,onset,voice):
        self.loop,self.advance,self.skip=self.transition_logs(onset,voice)
        super().step(likelihoods)


class OnsetPhoneTracker(PhoneTracker):
    def graph(self,search=False,local_line=None):
        return OnsetPhoneGraph(self.tokens,self.line_ids,self.line_count,self.stay,search,local_line)

    def accept(self,log_probs,voice,times,endpoint,onset_probability):
        probs=np.asarray(log_probs,dtype=np.float64);voice=np.asarray(voice,dtype=np.float64);times=np.asarray(times,dtype=np.float64)
        onset=np.asarray(onset_probability,dtype=np.float64)
        if (not np.isfinite(endpoint) or endpoint<=self.endpoint or probs.shape!=(len(times),40) or times.ndim!=1
                or voice.shape!=times.shape or onset.shape!=times.shape or not np.isfinite(probs).all()
                or not np.isfinite(times).all() or not np.isfinite(voice).all() or not np.isfinite(onset).all()
                or np.any((voice<0)|(voice>1)) or np.any((onset<0)|(onset>1))
                or len(times) and (times[0]<=self.last_time or np.any(np.diff(times)<=0) or times[-1]>endpoint)
                or len(times) and np.max(np.abs(np.logaddexp.reduce(probs,axis=1)))>1e-4):
            raise ValueError('Invalid received dense/onset chronology/probabilities')
        posterior=probs-np.log(self.weights);posterior-=np.logaddexp.reduce(posterior,axis=1,keepdims=True)
        likelihoods=posterior-self.config.prior_power*np.log(self.prior)
        for row,post,activity,t,boundary in zip(likelihoods,posterior,voice,times,onset):
            if self.next_recovery is None:self.next_recovery=float(t)+self.config.recovery_seconds
            before=self.main.score;self.main.step(row,float(boundary),float(activity))
            self.match_history.append((float(t),self.main.score-before))
            if activity>=self.config.voice_probability:self.last_voice=float(t)
            state=int(self.main.mass.argmax());label=self.main.labels[state]
            if label and np.exp(post[label])>=self.config.phone_probability:self.last_phone=float(t)
            self.history.append((float(t),row.copy(),float(activity),post.copy(),float(boundary)))
        self.history=[row for row in self.history if row[0]>=endpoint-self.config.recovery_seconds]
        self.match_history=[row for row in self.match_history if row[0]>=endpoint-1.]
        if len(times):self.last_time=float(times[-1])
        self.endpoint=endpoint;mass=self.main.posterior();best=int(mass.argmax());recovered=False;improvement=None
        if self.next_recovery is not None and endpoint>=self.next_recovery and len(self.history)>=50:
            self.next_recovery=endpoint+self.config.recovery_interval
            global_graph=self.graph(search=True);local=self.graph(local_line=max(0,best-1));evidence=0
            for _,row,activity,post,boundary in self.history:
                global_graph.step(row,boundary,activity);local.step(row,boundary,activity)
                evidence+=int(activity>=self.config.voice_probability and post.argmax()!=0)
            fresh=global_graph.posterior();winner=int(fresh.argmax())
            improvement=(global_graph.score-local.score)/len(self.history)
            if winner and fresh[winner]>=.99 and evidence>=4 and improvement>=self.config.recovery_margin:
                self.main=global_graph;mass=fresh;best=winner;self.recoveries+=1;recovered=True;self.last_phone=endpoint
                self.localized=winner-1 not in self.duplicates
        if (best>0 and best-1 not in self.duplicates and mass[best]>=.99
                and endpoint-self.last_phone<=1.2 and endpoint-self.last_voice<=self.config.voice_hold):self.localized=True
        gates={'line_mass':bool(best>0 and mass[best]>=self.config.line_mass),
            'recent_phone':bool(endpoint-self.last_phone<=1.2),'recent_voice':bool(endpoint-self.last_voice<=self.config.voice_hold),
            'distinct_occurrence':bool(self.localized or best-1 not in self.duplicates)}
        index=best-1 if all(gates.values()) else None
        return {'line_index':index,'best_line':best-1,'conditional_line_mass':float(mass[best]),'display_gates':gates,
            'reason':'received_dense_phone_learned_onset_HMM' if index is not None else 'abstain_uncertain_or_silence',
            'voice_age_seconds':min(1e6,endpoint-self.last_voice),'phone_age_seconds':min(1e6,endpoint-self.last_phone),
            'rolling_onset_guided_log_score':float(np.mean([row[1] for row in self.match_history])) if self.match_history else None,
            'mean_received_onset_probability':float(onset.mean()) if len(onset) else None,
            'recoveries':self.recoveries,'recovered':recovered,'recovery_score_margin':improvement,'boundary':None,'revisions':[]}
