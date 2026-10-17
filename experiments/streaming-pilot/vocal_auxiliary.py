"""Original-studio spectral targets, not teacher text or invented phone times.

Continue the own scratch onset backbone with one fresh training-only spectral
head. The normal inference path remains dense/onset/activity on mixtures.
"""
from functools import lru_cache
from pathlib import Path
import wave
import numpy as np
import torch
from torch import nn
from phone_onset_model import PhoneOnsetAcoustic
from model import STRIDE, RECEPTIVE, lengths


class VocalAuxiliary(PhoneOnsetAcoustic):
    def __init__(self, seed=0):
        super().__init__(seed)
        torch.manual_seed(seed + 707)
        self.vocal_spectrum = nn.Linear(256, 81)

    def initialize_onset_parent(self, state):
        result = self.load_state_dict(state, strict=False)
        if result.missing_keys != ['vocal_spectrum.weight', 'vocal_spectrum.bias'] or result.unexpected_keys:
            raise ValueError('Require exact own onset parent, only fresh vocal spectral head')

    def forward_vocal_chunk(self, pcm, state=None):
        features, tails = self.features.chunk(pcm, None if state is None else state['tails'])
        hidden = None if state is None else state['hidden']
        if features.shape[1]:
            previous = pcm.new_zeros(pcm.shape[0], 256) if hidden is None else hidden[-1]
            sequence, hidden = self.recurrent(self.projection(features), hidden)
            difference = sequence - torch.cat((previous[:, None], sequence[:, :-1]), dim=1)
            onset = self.onset(torch.cat((sequence, difference), dim=-1)).squeeze(-1)
            dense = self.ctc(sequence)
            voice = self.voice(sequence).squeeze(-1)
            spectrum = self.vocal_spectrum(sequence)
        else:
            dense = pcm.new_empty(pcm.shape[0], 0, 40)
            onset = pcm.new_empty(pcm.shape[0], 0)
            voice = onset.clone()
            spectrum = pcm.new_empty(pcm.shape[0], 0, 81)
        return dense, onset, voice, spectrum, {'tails': tails, 'hidden': hidden}

    def forward_onset_chunk(self, pcm, state=None):
        dense, onset, voice, _, state = self.forward_vocal_chunk(pcm, state)
        return dense, onset, voice, state


def supervised_vocals(model, pcm, prefix=None):
    state = None; skip = 0
    if prefix is not None and prefix.shape[-1]:
        count = prefix.shape[-1]
        if count % STRIDE: raise ValueError('Preserve original source spectral phase')
        with torch.no_grad(): _, _, _, _, state = model.forward_vocal_chunk(prefix)
        skip = count // STRIDE - max(0, int(lengths(torch.tensor(count))))
    dense, onset, voice, spectrum, _ = model.forward_vocal_chunk(pcm, state)
    return dense[:, skip:], onset[:, skip:], voice[:, skip:], spectrum[:, skip:]


def source_spectrum(model, pcm):
    """Fixed Hann/FFT/mel/log-energy transform of original source PCM only."""
    if pcm.ndim != 2 or pcm.shape[-1] < RECEPTIVE:
        raise ValueError('Expected source vocal samples on original16k clock')
    with torch.no_grad():
        return model.features.spectral(pcm.unfold(-1, RECEPTIVE, STRIDE)).detach()


def read_original_vocal(path, expected_samples):
    with wave.open(str(path)) as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth(), handle.getnframes()) != (16000, 1, 2, expected_samples):
            raise ValueError('Original studio vocal/mix sample clocks differ; no offset repair')
        return np.frombuffer(handle.readframes(expected_samples), dtype='<i2').astype(np.float32) / 32768


class StudioVocals:
    def __init__(self, corpus): self.corpus = corpus

    @lru_cache(maxsize=128)
    def audio(self, identity):
        # MusdbCorpus already verified original-vocals.wav against its source
        # manifest, alongside the exact paired mixture and human sections.
        path = self.corpus.songs[identity]['audio'].with_name('original-vocals.wav')
        return read_original_vocal(path, len(self.corpus.audio(identity)))

    def section(self, row):
        value = self.audio(row['id'])[row['left']:row['right']].copy()
        if len(value) != row['right'] - row['left']: raise ValueError('Truncated original vocal section')
        return value
