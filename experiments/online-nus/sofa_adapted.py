"""Load provenance-checked selected research states into the received-only worker."""
import json
from pathlib import Path
from time import perf_counter
import torch
from prepare_muljam import HERE,sha256
from sofa_heads import SofaHeads


class SofaAdapted(SofaHeads):
    def __init__(self,deadline,training,kind):
        if kind not in ('head','full'): raise ValueError('Matched head/full candidate required')
        started=perf_counter(); training=Path(training)
        receipt=json.loads((training/'receipt.json').read_text())
        experiment=json.loads((training/'experiment.json').read_text())
        if (len(receipt['candidates'])!=2 or {r['kind'] for r in receipt['candidates']}!={'head','full'}
                or receipt['experiment_sha256']!=sha256(training/'experiment.json')
                or experiment['plan_sha256']!=sha256(HERE/'sofa-adaptation-plan-v1.json')):
            raise ValueError('Both frozen adaptation candidates and exact plan required')
        for name in ('sofa-edge-label-amendment-v1.json','display-precision-amendment-v1.json','display-precision-union-amendment-v1.json'):
            if experiment['source_sha256'][name]!=sha256(HERE/name): raise ValueError('Frozen training amendment changed')
        selected=next(row for row in receipt['candidates'] if row['kind']==kind)
        state=training/kind/'selected.pt'
        if sha256(state)!=selected['selected_state_sha256']: raise ValueError('Selected state changed')
        if torch.serialization.get_unsafe_globals_in_checkpoint(state): raise ValueError('No unsafe selected checkpoint permitted')
        super().__init__(deadline,vocals=False)
        base=self.model_sha256
        values=torch.load(state,weights_only=True,map_location='cpu')
        (self.model.head if kind=='head' else self.model).load_state_dict(values,strict=True)
        self.model.eval(); self.model_sha256=selected['selected_state_sha256']
        self.adaptation={'kind':kind,'base_model_sha256':base,'selected_state_sha256':self.model_sha256,
            'selected_step':selected['selected_step'],'weak_validation_loss':selected['selected_weak_loss'],
            'training_receipt_sha256':sha256(training/'receipt.json'),'training_experiment_sha256':sha256(training/'experiment.json')}
        self.load_seconds=perf_counter()-started
