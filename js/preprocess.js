/* Convert a grayscale ink image into the 784 bytes expected by MNIST. */
(function (root) {
  'use strict';
  const SIZE = 28;
  const CONTENT_SIZE = 20;
  const INK_THRESHOLD = 12;

  // Find the smallest rectangle containing visible ink.
  function findBounds(gray, width, height) {
    let left = width, top = height, right = -1, bottom = -1;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (gray[y * width + x] > INK_THRESHOLD) {
          left = Math.min(left, x);
          right = Math.max(right, x);
          top = Math.min(top, y);
          bottom = Math.max(bottom, y);
        }
      }
    }
    return right < left ? null : { left, top, right, bottom };
  }

  // Area averaging keeps antialiasing and avoids losing narrow strokes.
  function sampleArea(gray, width, x0, y0, x1, y1) {
    let sum = 0;
    for (let y = Math.floor(y0); y < Math.ceil(y1); y++) {
      const dy = Math.min(y + 1, y1) - Math.max(y, y0);
      for (let x = Math.floor(x0); x < Math.ceil(x1); x++) {
        const dx = Math.min(x + 1, x1) - Math.max(x, x0);
        if (dx > 0 && dy > 0) sum += gray[y * width + x] * dx * dy;
      }
    }
    return Math.round(sum / ((x1 - x0) * (y1 - y0)));
  }

  function preprocess(gray, width, height) {
    if (!Number.isInteger(width) || !Number.isInteger(height) ||
        width <= 0 || height <= 0 || !gray || gray.length !== width * height) {
      throw new TypeError('Invalid grayscale image dimensions');
    }
    const pixels = new Uint8Array(SIZE * SIZE);
    const bounds = findBounds(gray, width, height);
    if (!bounds) return { pixels, isBlank: true, bounds: null, centroid: null };

    const sw = bounds.right - bounds.left + 1;
    const sh = bounds.bottom - bounds.top + 1;
    const scale = CONTENT_SIZE / Math.max(sw, sh);
    const dw = Math.max(1, Math.round(sw * scale));
    const dh = Math.max(1, Math.round(sh * scale));
    const ox = Math.floor((SIZE - dw) / 2);
    const oy = Math.floor((SIZE - dh) / 2);
    let mass = 0, weightedX = 0, weightedY = 0;

    // Crop, scale, and place the result at the geometric center.
    for (let y = 0; y < dh; y++) {
      for (let x = 0; x < dw; x++) {
        const x0 = bounds.left + x * sw / dw;
        const y0 = bounds.top + y * sh / dh;
        const x1 = Math.min(bounds.right + 1, bounds.left + (x + 1) * sw / dw);
        const y1 = Math.min(bounds.bottom + 1, bounds.top + (y + 1) * sh / dh);
        const value = sampleArea(gray, width, x0, y0, x1, y1);
        pixels[(oy + y) * SIZE + ox + x] = value;
        mass += value;
        weightedX += value * (ox + x);
        weightedY += value * (oy + y);
      }
    }

    if (!mass) return { pixels, isBlank: true, bounds: null, centroid: null };
    const cx = weightedX / mass;
    const cy = weightedY / mass;
    // Translate toward the brightness centroid; clamp to retain the entire crop.
    const target = (SIZE - 1) / 2;
    const dx = Math.max(-ox, Math.min(SIZE - ox - dw, Math.round(target - cx)));
    const dy = Math.max(-oy, Math.min(SIZE - oy - dh, Math.round(target - cy)));
    const centered = new Uint8Array(SIZE * SIZE);
    for (let y = 0; y < dh; y++) {
      for (let x = 0; x < dw; x++) {
        centered[(oy + dy + y) * SIZE + ox + dx + x] = pixels[(oy + y) * SIZE + ox + x];
      }
    }
    return { pixels: centered, isBlank: false, bounds, centroid: { x: cx + dx, y: cy + dy } };
  }

  function fromCanvas(canvas) {
    const { width, height } = canvas;
    const rgba = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, width, height).data;
    const gray = new Uint8Array(width * height);
    // Only ink opacity enters the model. The stationery and grid are CSS.
    for (let i = 0; i < gray.length; i++) gray[i] = rgba[i * 4 + 3];
    return preprocess(gray, width, height);
  }

  const api = { preprocess, fromCanvas };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.MnistPreprocess = api;
})(globalThis);

