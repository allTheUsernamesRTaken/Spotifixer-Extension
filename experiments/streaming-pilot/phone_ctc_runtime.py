"""Evaluate the actual trained sequence head, never reinterpret dense silence.

Sequence0 is its separately learned CTC blank. The dense40-class head's silence
output is not used. Share received clocks/gates/recovery with dense-phone replay;
use a genuine CTC graph, identity emissions and no CE/prior/dwell correction.
"""
import numpy as np
import torch
from phone_sequence import PhoneSequenceAcoustic
from incremental_model import IncrementalStream
from phone_alignment import PhoneTracker,Config


class PhoneCtcAcoustic(PhoneSequenceAcoustic):
    def forward_chunk(self,pcm,state=None):
        _,sequence,voice,state=self.forward_sequence_chunk(pcm,state)
        return sequence,voice,state


class PhoneCtcStream(IncrementalStream):
    def __init__(self,model,device='cpu'):super().__init__(model,device,right_context=0.)
    def reset(self):
        super().reset();self.pending=torch.empty(0,40)


class PhoneCtcGraph:
    def __init__(self,tokens,line_ids,line_count,search=False,local_line=None,end_blank_line='gap'):
        if (not tokens or len(tokens)!=len(line_ids) or min(tokens)<=0 or max(tokens)>=40
                or min(line_ids)<0 or max(line_ids)>=line_count):raise ValueError('Invalid supplied CTC phones')
        if end_blank_line not in ('gap','previous_line'):raise ValueError('Unknown CTC end-blank display policy')
        self.labels=np.zeros(2*len(tokens)+1,dtype=np.int64);self.labels[1::2]=tokens
        self.lines=np.r_[-1,np.repeat(line_ids,2)]
        # Preserve the original gap policy as an explicit baseline. CTC blank
        # means no new label, not acoustic silence. The alternative retains the
        # previous line during its trailing blanks; unchanged voice/recent-phone
        # gates still decide whether there is enough evidence to display it.
        if end_blank_line=='gap':
            for index in range(len(tokens)):
                if index+1==len(tokens) or line_ids[index+1]!=line_ids[index]:self.lines[2*index+2]=-1
        self.skip=np.zeros(len(self.labels),dtype=bool);self.skip[3::2]=np.asarray(tokens[1:])!=np.asarray(tokens[:-1])
        self.mass=np.full(len(self.labels),-np.inf);self.line_count=line_count;self.score=0.;self.count=0
        if search or local_line is not None:
            positions=np.arange(0,len(self.labels)-1,2)
            if local_line is not None:positions=positions[np.asarray(line_ids)==local_line]
            if not len(positions):raise ValueError('No supplied phones for local CTC recovery')
            self.mass[positions]=-np.log(len(positions))
        else:self.mass[0]=0.

    def step(self,log_probs):
        previous=self.mass;skip=np.r_[-np.inf,-np.inf,previous[:-2]];skip[~self.skip]=-np.inf
        values=np.logaddexp(np.logaddexp(previous,np.r_[-np.inf,previous[:-1]]),skip)+log_probs[self.labels]
        normalizer=float(np.logaddexp.reduce(values));self.mass=values-normalizer;self.score+=normalizer;self.count+=1

    def posterior(self):
        values=np.full(self.line_count+1,-np.inf);np.logaddexp.at(values,self.lines+1,self.mass)
        return np.exp(values)


class PhoneCtcTracker(PhoneTracker):
    def __init__(self,tokens,line_ids,line_count,config=Config(prior_power=0.),end_blank_line='gap'):
        if config.prior_power!=0:raise ValueError('CTC scores require identity emissions, no training-prior correction')
        if end_blank_line not in ('gap','previous_line'):raise ValueError('Unknown CTC end-blank display policy')
        self.end_blank_line=end_blank_line
        self.tokens=list(tokens);self.line_ids=list(line_ids);self.line_count=line_count;self.config=config
        signatures=[tuple(token for token,line in zip(tokens,line_ids) if line==index) for index in range(line_count)]
        self.duplicates={index for index,signature in enumerate(signatures) if signatures.count(signature)>1}
        # Shared filtering applies log(weights) and prior_power*log(prior).
        # These identity constants make both exactly zero; no learned or fake
        # phone-frequency/duration statistics are supplied for CTC alignment.
        self.weights=np.ones(40);self.prior=np.full(40,1/40);self.reset()

    def graph(self,search=False,local_line=None):
        return PhoneCtcGraph(self.tokens,self.line_ids,self.line_count,search,local_line,self.end_blank_line)

    def accept(self,log_probs,voice,times,endpoint):
        result=super().accept(log_probs,voice,times,endpoint)
        result['rolling_sequence_log_likelihood']=result.pop('rolling_match_log_ratio')
        result['reason']='received_phone_CTC' if result['line_index'] is not None else 'abstain_uncertain_blank_or_voice'
        return result
