"""Availability-time prefix selection and abstention, no reference inputs."""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class Config:
    minimum_margin:float=0.
    silence_hold_seconds:float=0.6


class Tracker:
    def __init__(self,word_ids,line_for_word,silence_phones,config=Config()):
        if len(word_ids)!=len(line_for_word) or not word_ids:
            raise ValueError('A complete lyric word/line mapping is required')
        self.ids=word_ids;self.lines=line_for_word;self.silence=set(silence_phones)
        self.config=config;self.last_voice=-math.inf;self.previous_prefix=-1.

    def accept(self,observed):
        end=observed['prefix_end'];words=observed['words'];frames=observed['frames']
        if not math.isfinite(end) or end<=self.previous_prefix or words!=self.ids[:len(words)]:
            raise ValueError('Invalid or nonmonotonic partial lyric prefix')
        self.previous_prefix=end
        index=self.lines[len(words)-1] if words and frames else None
        costs={}
        for count,cost in observed.get('endpoint_costs',[]):
            if type(count) is not int or not 0<=count<=len(self.ids) or not math.isfinite(cost):
                raise ValueError('Invalid partial path cost')
            line=self.lines[count-1] if count else None
            costs[line]=min(costs.get(line,math.inf),cost)
        own=costs.get(index,math.inf)
        competitor=min([v for k,v in costs.items() if k!=index],default=math.inf)
        margin=competitor-own if math.isfinite(own) else None
        at=frames*.03
        if frames and observed['last_phone'] not in self.silence and observed['last_phone']>=0:
            self.last_voice=at
        recent=at-self.last_voice<=self.config.silence_hold_seconds
        supported=(self.config.minimum_margin==0 or (margin is not None and margin>=self.config.minimum_margin))
        prediction=index if recent and supported else None
        return {'line_index':prediction,'best_line':index,'margin':margin if margin is not None and math.isfinite(margin) else None,
                'voice_age_seconds':min(1e6,at-self.last_voice),'reason':'partial_nus' if prediction is not None else 'uncertain_nus',
                'boundary':None,'revisions':[]}


def config_dict(config):return asdict(config)
