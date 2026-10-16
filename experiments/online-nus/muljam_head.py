"""Small left-context-only phoneme CTC heads over frozen NUS features."""
import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.left = 4*dilation
        self.depthwise = nn.Conv1d(128,128,5,dilation=dilation,groups=128)
        self.pointwise = nn.Linear(128,128)

    def forward(self, values):
        hidden = self.depthwise(F.pad(values.transpose(1,2),(self.left,0))).transpose(1,2)
        return values+F.gelu(self.pointwise(hidden))

    def step(self, values, history):
        previous = values.new_zeros(values.shape[0],self.left,128) if history is None else history
        combined = torch.cat((previous,values),dim=1)
        hidden = self.depthwise(combined.transpose(1,2)).transpose(1,2)
        return values+F.gelu(self.pointwise(hidden)),combined[:,-self.left:].clone()


class Head(nn.Module):
    def __init__(self, kind, classes=40):
        super().__init__()
        if kind not in ('linear','temporal'):
            raise ValueError('Unknown frozen head architecture')
        self.kind = kind
        if kind == 'linear':
            self.output = nn.Linear(256,classes)
        else:
            self.norm = nn.LayerNorm(256)
            self.input = nn.Linear(256,128)
            self.blocks = nn.ModuleList(CausalBlock(dilation) for dilation in (1,2,4))
            self.output = nn.Linear(128,classes)

    def forward(self, values):
        if self.kind == 'linear':
            return self.output(values)
        hidden = F.gelu(self.input(self.norm(values)))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(hidden)

    def step(self, values, state=None):
        """Emit only new frames, retaining exactly the causal convolution history."""
        if values.shape[1] == 0:
            return values.new_empty(values.shape[0],0,self.output.out_features),state
        if self.kind == 'linear':
            return self.output(values),None
        hidden = F.gelu(self.input(self.norm(values)))
        previous = [None]*len(self.blocks) if state is None else state
        next_state = []
        for block,history in zip(self.blocks,previous):
            hidden,history = block.step(hidden,history)
            next_state.append(history)
        return self.output(hidden),next_state


def verify_contract(kind, device='cpu'):
    """Random future replacement and independent packet/full parity, no data labels."""
    torch.manual_seed(17)
    model = Head(kind).to(device).eval()
    values = torch.randn(2,101,256,device=device)
    with torch.inference_mode():
        expected = model(values)
        changed = values.clone()
        changed[:,57:] = torch.randn_like(changed[:,57:])*30
        prefix_error = float((expected[:,:57]-model(changed)[:,:57]).abs().max())
        parts,state = [],None
        for left,right in ((0,1),(1,4),(4,23),(23,24),(24,57),(57,101)):
            logits,state = model.step(values[:,left:right],state)
            parts.append(logits)
        parity_error = float((expected-torch.cat(parts,dim=1)).abs().max())
    if prefix_error != 0 or parity_error > 2e-5:
        raise ValueError(f'Head causal contract failed: {prefix_error}, {parity_error}')
    return {'kind':kind,'future_replacement_max_error':prefix_error,'packet_full_max_logit_error':parity_error,
            'parameters':sum(value.numel() for value in model.parameters()),'left_context_frames':28 if kind=='temporal' else 0}
