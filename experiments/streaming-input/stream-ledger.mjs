// Transport scaffold: commit only a contiguous PCM prefix; no ML or future audio.
export class StreamLedger {
  constructor({ sampleRate = 16000, maxPending = 8, onCommit = () => {} } = {}) {
    this.sampleRate = sampleRate; this.maxPending = maxPending; this.onCommit = onCommit;
    this.pending = new Map(); this.nextSequence = 0; this.committedSamples = 0;
    this.duplicates = 0; this.maxBuffered = 0;
  }
  accept(packet) {
    const { sequence, startSample, endSample, pcm, sampleRate } = packet;
    if (![sequence, startSample, endSample].every(Number.isSafeInteger) || sequence < 0 || startSample < 0
      || endSample <= startSample || sampleRate !== this.sampleRate || !(pcm instanceof ArrayBuffer)
      || pcm.byteLength !== (endSample - startSample) * 2 || endSample - startSample > sampleRate) {
      throw new Error("Invalid PCM packet");
    }
    if (sequence < this.nextSequence || this.pending.has(sequence)) { this.duplicates++; return; }
    if (sequence > this.nextSequence && this.pending.size >= this.maxPending) throw new Error("Audio reorder buffer is full");
    this.pending.set(sequence, packet);
    this.maxBuffered = Math.max(this.maxBuffered, this.pending.size);
    while (this.pending.has(this.nextSequence)) {
      const next = this.pending.get(this.nextSequence);
      if (next.startSample !== this.committedSamples) throw new Error("PCM sample continuity was broken");
      this.pending.delete(this.nextSequence++);
      this.committedSamples = next.endSample;
      this.onCommit(next);
    }
  }
}
