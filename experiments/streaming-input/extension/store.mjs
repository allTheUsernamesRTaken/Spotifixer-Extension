export async function captureStore(mode, operation) {
  const db = await new Promise((resolve, reject) => {
    const request = indexedDB.open("spotifixer-capture-lab", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("captures");
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  try {
    return await new Promise((resolve, reject) => {
      const transaction = db.transaction("captures", mode);
      const request = operation(transaction.objectStore("captures"));
      transaction.oncomplete = () => resolve(request.result);
      transaction.onerror = () => reject(transaction.error);
      transaction.onabort = () => reject(transaction.error || new Error("Capture storage aborted"));
    });
  } finally { db.close(); }
}
export const readCapture = () => captureStore("readonly", store => store.get("latest"));
export const saveCapture = value => captureStore("readwrite", store => store.put(value, "latest"));

export function wavBytes(chunks, sampleRate = 16000) {
  let frames = 0;
  for (const [sequence, chunk] of chunks.entries()) {
    if (chunk.sequence !== sequence || chunk.startSample !== frames
      || chunk.endSample - chunk.startSample !== chunk.pcm.byteLength / 2 || chunk.sampleRate !== sampleRate) {
      throw new Error("Capture packets are incomplete or out of order.");
    }
    frames = chunk.endSample;
  }
  const bytes = new Uint8Array(44 + frames * 2);
  const view = new DataView(bytes.buffer);
  const ascii = (offset, value) => [...value].forEach((letter, index) => view.setUint8(offset + index, letter.charCodeAt(0)));
  ascii(0, "RIFF"); view.setUint32(4, 36 + frames * 2, true); ascii(8, "WAVE");
  ascii(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); ascii(36, "data"); view.setUint32(40, frames * 2, true);
  for (const chunk of chunks) bytes.set(new Uint8Array(chunk.pcm), 44 + chunk.startSample * 2);
  return bytes;
}
