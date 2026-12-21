/* Forward pass of the 784 -> 128 -> 10 BP network, in the browser.
 * Weights come from js/model.js, exported unchanged from the C project's
 * models/mnist_model.bin; the maths mirrors src/network.c so the packaged
 * site returns the same probabilities as the native DLL.
 */
(function (root) {
  'use strict';

  const INPUT_SIZE = 784;
  const HIDDEN_SIZE = 128;
  const OUTPUT_SIZE = 10;
  const HEADER_SIZE = 20;
  const MAGIC = 0x42504e4e;
  const VERSION = 1;

  let network = null;
  let readyPromise = null;

  function decode(text) {
    const binary = atob(text);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes;
  }

  function load() {
    if (network) return network;
    const encoded = root.MNIST_MODEL_BASE64;
    if (typeof encoded !== 'string' || !encoded) {
      throw new Error('模型权重未加载');
    }
    const bytes = decode(encoded);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (bytes.byteLength < HEADER_SIZE ||
        view.getUint32(0, true) !== MAGIC ||
        view.getUint32(4, true) !== VERSION ||
        view.getUint32(8, true) !== INPUT_SIZE ||
        view.getUint32(12, true) !== HIDDEN_SIZE ||
        view.getUint32(16, true) !== OUTPUT_SIZE) {
      throw new Error('模型文件格式不正确');
    }
    const count = INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE +
                  HIDDEN_SIZE * OUTPUT_SIZE + OUTPUT_SIZE;
    if (bytes.byteLength !== HEADER_SIZE + count * 4) {
      throw new Error('模型文件长度不正确');
    }
    // Copy past the header: the offset is not 4-byte aligned in the original
    // buffer, and Float32Array requires a multiple of 4.
    const floats = new Float32Array(bytes.buffer.slice(
      bytes.byteOffset + HEADER_SIZE, bytes.byteOffset + bytes.byteLength));
    let offset = 0;
    const w1 = floats.subarray(offset, offset += INPUT_SIZE * HIDDEN_SIZE);
    const b1 = floats.subarray(offset, offset += HIDDEN_SIZE);
    const w2 = floats.subarray(offset, offset += HIDDEN_SIZE * OUTPUT_SIZE);
    const b2 = floats.subarray(offset, offset += OUTPUT_SIZE);
    network = { w1, b1, w2, b2, hidden: new Float32Array(HIDDEN_SIZE),
                inputs: new Float32Array(INPUT_SIZE), output: new Float32Array(OUTPUT_SIZE) };
    return network;
  }

  function sigmoid(z) {
    return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
  }

  function predict(pixels) {
    if (!pixels || pixels.length !== INPUT_SIZE) {
      throw new TypeError('需要 784 字节灰度数据');
    }
    const net = load();
    const { w1, b1, w2, b2, hidden, inputs, output } = net;
    for (let i = 0; i < INPUT_SIZE; i++) inputs[i] = pixels[i] / 255;

    for (let h = 0; h < HIDDEN_SIZE; h++) {
      let z = b1[h];
      const base = h * INPUT_SIZE;
      for (let j = 0; j < INPUT_SIZE; j++) z += w1[base + j] * inputs[j];
      hidden[h] = sigmoid(z);
    }

    let max = -Infinity;
    for (let o = 0; o < OUTPUT_SIZE; o++) {
      let z = b2[o];
      const base = o * HIDDEN_SIZE;
      for (let h = 0; h < HIDDEN_SIZE; h++) z += w2[base + h] * hidden[h];
      output[o] = z;
      if (z > max) max = z;
    }

    let sum = 0;
    for (let o = 0; o < OUTPUT_SIZE; o++) {
      const value = Math.exp(output[o] - max);
      output[o] = value;
      sum += value;
    }
    let digit = 0;
    for (let o = 0; o < OUTPUT_SIZE; o++) {
      output[o] /= sum;
      if (output[o] > output[digit]) digit = o;
    }
    return { digit, confidence: output[digit], probabilities: Array.from(output) };
  }

  // Resolves once the weights are parsed; rejects with a readable reason.
  function ready() {
    if (!readyPromise) {
      readyPromise = Promise.resolve().then(load).then(() => undefined);
    }
    return readyPromise;
  }

  const api = { predict, ready, INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE };
  root.MnistModel = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
