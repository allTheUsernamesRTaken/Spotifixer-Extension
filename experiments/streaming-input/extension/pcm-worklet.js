// Sample-clock chunking: only samples delivered to process() can enter a packet.
class PCMCollector extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.limit = options.processorOptions.maxSamples;
    this.buffer = new Int16Array(sampleRate);
    this.used = 0;
    this.total = 0;
    this.sequence = 0;
    this.squares = 0;
    this.peak = 0;
    this.clipped = 0;
    this.done = false;
    this.contextEndSeconds = 0;
    this.port.onmessage = event => { if (event.data.type === "stop") this.finish(); };
  }
  flush() {
    if (!this.used) return;
    const pcm = this.buffer.slice(0, this.used);
    this.port.postMessage({ type: "chunk", sequence: this.sequence++, sampleRate,
      startSample: this.total - this.used, endSample: this.total,
      contextEndSeconds: this.contextEndSeconds, rms: Math.sqrt(this.squares / this.used),
      peak: this.peak, clippedSamples: this.clipped, pcm: pcm.buffer }, [pcm.buffer]);
    this.used = 0;
    this.squares = 0;
    this.peak = 0;
    this.clipped = 0;
  }
  finish() {
    if (this.done) return;
    this.flush();
    this.done = true;
    this.port.postMessage({ type: "complete" });
  }
  process(inputs) {
    if (this.done) return false;
    const channels = inputs[0];
    if (!channels?.length) return true;
    for (let index = 0; index < channels[0].length; index++) {
      let value = 0;
      for (const channel of channels) value += channel[index] / channels.length;
      this.squares += value * value;
      this.peak = Math.max(this.peak, Math.abs(value));
      this.clipped += Math.abs(value) >= 1 ? 1 : 0;
      value = Math.max(-1, Math.min(1, value));
      this.buffer[this.used++] = Math.round(value * (value < 0 ? 32768 : 32767));
      this.total++;
      this.contextEndSeconds = (currentFrame + index + 1) / sampleRate;
      if (this.used === this.buffer.length) this.flush();
      if (this.total >= this.limit) { this.finish(); break; }
    }
    return !this.done;
  }
}
registerProcessor("pcm-collector", PCMCollector);
