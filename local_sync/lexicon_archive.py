"""Lossless per-word pronunciation archive reader using only the standard library.

Archive preparation is deliberately separate from per-song inference. It refuses
shared cross-word states rather than approximating an unsupported source graph.
"""
from collections import deque
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct
import time
import zlib

MAGIC = 2125659606
ENTRY = struct.Struct('<iQIII')
ARC = struct.Struct('<iifi')


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


class ArchivedLexicon:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.info = json.loads((self.directory / 'archive.json').read_text())
        if self.info.get('schema') != 1 or type(self.info.get('words')) is not int or not 1 <= self.info['words'] <= 500_000:
            raise ValueError('Unknown pronunciation archive version')
        self.handles, self.maps = [], []
        try:
            for name in ['words.idx', 'lexicon.bin']:
                path = self.directory / name
                if path.stat().st_size != self.info['files'][name]['bytes']:
                    raise ValueError('Pronunciation archive is truncated')
                handle = path.open('rb')
                self.handles.append(handle)
                self.maps.append(mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ))
            self.index, self.blobs = self.maps
            if (len(self.index) != self.info['words'] * ENTRY.size
                    or digest(self.directory / 'words.idx') != self.info['files']['words.idx']['sha256']):
                raise ValueError('Invalid pronunciation word index')
            core = (self.directory / 'core.bin').read_bytes()
            if digest(self.directory / 'core.bin') != self.info['files']['core.bin']['sha256']:
                raise ValueError('Pronunciation core checksum mismatch')
            self.core = []
            position = 0
            for state in range(3):
                final, count = struct.unpack_from('<fI', core, position)
                position += 8
                arcs = [ARC.unpack_from(core, position + i * ARC.size) for i in range(count)]
                position += count * ARC.size
                if (math.isnan(final) or final == -math.inf
                        or any(a[0] < 0 or a[1] or not math.isfinite(a[2]) or not 0 <= a[3] < 3 for a in arcs)):
                    raise ValueError('Invalid pronunciation core')
                self.core.append((final, arcs))
            if position != len(core):
                raise ValueError('Unexpected pronunciation core bytes')
        except Exception:
            self.close()
            raise

    def close(self):
        for data in self.maps:
            data.close()
        for handle in self.handles:
            handle.close()
        self.maps, self.handles = [], []

    def word(self, word, max_states):
        lo, hi = 0, self.info['words']
        while lo < hi:
            mid = (lo + hi) // 2
            value = ENTRY.unpack_from(self.index, mid * ENTRY.size)[0]
            if value < word:
                lo = mid + 1
            else:
                hi = mid
        if lo == self.info['words']:
            return [], []
        value, offset, compressed, size, crc = ENTRY.unpack_from(self.index, lo * ENTRY.size)
        if value != word:
            return [], []
        if not 8 <= size <= 128 * 1024**2 or not compressed or offset + compressed > len(self.blobs):
            raise ValueError('Invalid pronunciation block bounds')
        decoder = zlib.decompressobj()
        raw = decoder.decompress(self.blobs[offset:offset + compressed], size + 1)
        if len(raw) != size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail or zlib.crc32(raw) != crc:
            raise ValueError('Pronunciation block checksum mismatch')
        roots, private = struct.unpack_from('<II', raw)
        if roots > max_states or private > max_states:
            raise ValueError('Song pronunciation graph exceeds local state limit')
        position = 8

        def arcs(count, expected_output):
            nonlocal position
            if position + count * ARC.size > len(raw):
                raise ValueError('Truncated pronunciation arcs')
            result = [ARC.unpack_from(raw, position + i * ARC.size) for i in range(count)]
            position += count * ARC.size
            if any(a[0] < 0 or a[1] != expected_output or not -3 <= a[3] < private or not math.isfinite(a[2]) for a in result):
                raise ValueError('Invalid pronunciation arc')
            return result

        root_arcs = arcs(roots, word)
        states = []
        for _ in range(private):
            if position + 8 > len(raw):
                raise ValueError('Truncated pronunciation state')
            final, count = struct.unpack_from('<fI', raw, position)
            position += 8
            if math.isnan(final) or final == -math.inf:
                raise ValueError('Invalid pronunciation final weight')
            states.append((final, arcs(count, 0)))
        if position != len(raw):
            raise ValueError('Unexpected pronunciation block bytes')
        return root_arcs, states

    def extract(self, word_ids, destination, max_states=2_000_000, deadline=None):
        started = time.perf_counter()
        words = sorted(set(map(int, word_ids)))
        if not words or words[0] <= 0 or len(words) > 10000:
            raise ValueError('Positive bounded lyric word IDs required')
        graphs, root_arcs = {}, []
        count = 3
        for word in words:
            if deadline and time.time() >= deadline:
                raise TimeoutError('Work-period deadline')
            roots, states = self.word(word, max_states - count)
            graphs[word] = states
            count += len(states)
            root_arcs.extend((word, arc) for arc in roots)
        destination = Path(destination)
        temporary = destination.with_suffix(destination.suffix + '.partial')
        if destination.exists() or temporary.exists():
            raise FileExistsError('Subset output already exists')
        mapping, pending = {0: 0}, deque([0])
        arcs_written = 0
        with temporary.open('w+b') as out:
            out.write(struct.pack('<i', MAGIC))
            for name in [b'vector', b'standard']:
                out.write(struct.pack('<i', len(name)) + name)
            out.write(struct.pack('<iiQq', 2, 0, 0, 0))
            count_position = out.tell()
            out.write(struct.pack('<qq', 0, 0))
            while pending:
                if deadline and time.time() >= deadline:
                    raise TimeoutError('Work-period deadline')
                state = pending.popleft()
                if isinstance(state, int):
                    final, core_arcs = self.core[state]
                    selected = [(None, arc) for arc in core_arcs]
                    if state == 1:
                        selected.extend(root_arcs)
                else:
                    word, local = state
                    final, private_arcs = graphs[word][local]
                    selected = [(word, arc) for arc in private_arcs]
                out.write(struct.pack('<fq', final, len(selected)))
                for word, arc in selected:
                    input_label, output_label, weight, target = arc
                    next_state = target if word is None else -target - 1 if target < 0 else (word, target)
                    if next_state not in mapping:
                        if len(mapping) >= max_states:
                            raise ValueError('Song pronunciation graph exceeds local state limit')
                        mapping[next_state] = len(mapping)
                        pending.append(next_state)
                    out.write(ARC.pack(input_label, output_label, weight, mapping[next_state]))
                    arcs_written += 1
            out.seek(count_position)
            out.write(struct.pack('<qq', len(mapping), arcs_written))
        temporary.replace(destination)
        return {'mode': 'exact lossless archived NUS pronunciation subgraph',
                'source_sha256': self.info['source_sha256'], 'word_ids': words,
                'states': len(mapping), 'arcs': arcs_written,
                'output_sha256': digest(destination), 'output_bytes': destination.stat().st_size,
                'extract_seconds': time.perf_counter() - started}
