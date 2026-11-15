import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from ml.data import LineDataset, LengthBatchSampler, canonical, collate, read_manifest, training_window


def test_windows_reject_infeasible_repetitions_and_unreceived_right_context():
    line = dict(left=16000, right=16000+640*2, canonical_text="aaa")
    with pytest.raises(ValueError, match="ctc_frames"):
        training_window(line, 32000)
    line.update(right=32000, canonical_text="hello")
    window = training_window(line, 64000)
    assert window["start"] % 2560 == 0
    assert window["end"] > line["right"]
    with pytest.raises(ValueError, match="right_context"):
        training_window(line, line["right"])


def test_flac_windows_retain_exact_samples_and_batch_padding(tmp_path):
    pcm = (np.arange(64000, dtype=np.int32) % 8000).astype(np.int16)
    sf.write(tmp_path / "audio.flac", pcm, 16000, subtype="PCM_16")
    lines = [dict(index=i, left=start, right=start+16000, canonical_text="hello", start=start/16000,
                  end=start/16000+1, text="hello") for i, start in enumerate((16000, 32000))]
    manifest = dict(songs=[dict(id="song", split="train", status="ready", samples=64000,
                               audio="audio.flac", lines=lines)])
    dataset = LineDataset(manifest, tmp_path, "train")
    for item in dataset:
        row = item["row"]
        np.testing.assert_array_equal(item["pcm"].numpy(), pcm[row["start"]:row["end"]].astype(np.float32)/32768)
    batch = collate([dataset[0], dataset[1]])
    assert batch["input_samples"] <= batch["padded_samples"]
    assert batch["target_lengths"].tolist() == [5, 5]
    assert batch["pcm"].shape[0] == 2


def test_length_sampler_covers_every_example_on_each_epoch():
    class Data:
        rows = [dict(start=0, end=(i*37)%100+1) for i in range(101)]
    sampler = LengthBatchSampler(Data(), 8, 14, bucket_batches=4)
    first = list(sampler)
    assert sorted(i for batch in first for i in batch) == list(range(101))
    sampler.epoch = 1
    second = list(sampler)
    assert sorted(i for batch in second for i in batch) == list(range(101))
    assert first != second


def test_test_split_is_rejected_before_audio_access(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dict(songs=[dict(split="test")])))
    with pytest.raises(PermissionError):
        read_manifest(path)
    with pytest.raises(PermissionError):
        LineDataset(dict(songs=[]), tmp_path, "test")
    assert canonical("We're - HERE!") == "we're|here"
    with pytest.raises(ValueError):
        canonical("room 42")
