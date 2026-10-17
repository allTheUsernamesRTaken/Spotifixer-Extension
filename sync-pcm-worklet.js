class SyncPCM extends AudioWorkletProcessor {
  constructor(options = {}) {
    super();
    const packetSamples = options.processorOptions?.packetSamples ?? 16000;
    if (![3840, 16000].includes(packetSamples)) throw new Error('Unsupported capture packet size');
    this.buffer = new Int16Array(packetSamples);
    this.used = 0;
    this.epoch = 0;
    this.port.onmessage = event => {
      if (event.data.type === "reset") { this.used = 0; this.epoch = event.data.epoch; }
      if (event.data.type === "flush") {
        const pcm = this.buffer.slice(0, this.used);
        this.used = 0;
        this.port.postMessage({ pcm: pcm.buffer, epoch: this.epoch, flushed: event.data.requestId }, [pcm.buffer]);
      }
    };
  }
  process(inputs) {
    const channels = inputs[0];
    if (!channels?.length) return true;
    for (let i = 0; i < channels[0].length; i++) {
      let value = 0;
      for (const channel of channels) value += channel[i] / channels.length;
      value = Math.max(-1, Math.min(1, value));
      this.buffer[this.used++] = Math.round(value * (value < 0 ? 32768 : 32767));
      if (this.used === this.buffer.length) {
        const pcm = this.buffer.slice();
        this.port.postMessage({ pcm: pcm.buffer, epoch: this.epoch }, [pcm.buffer]);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor("sync-pcm", SyncPCM);
