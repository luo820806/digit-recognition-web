'use strict';
const $ = id => document.getElementById(id);
const canvas = $('drawing-canvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
const preview = $('preview-canvas').getContext('2d');
const brush = $('brush-size');
const modal = $('modal');
const button = $('predict-btn');
const strokes = [];
const records = [];
let pointer = null;
let input, frame, busy = false;
let healthVersion = 0;

const rows = Array.from({ length: 10 }, (_, digit) => {
  const row = document.createElement('li');
  row.innerHTML = '<span>' + digit + '</span><div class="track"><div class="fill"></div></div><span class="percent"></span>';
  $('probabilities').append(row);
  return row;
});

function pct(p) {
  if (p > 0 && p < 0.001) return '<0.1%';
  if (p > 0.999 && p < 1) return '>99.9%';
  return (100 * p).toFixed(1) + '%';
}

function showResult(data) {
  $('digit').textContent = data ? data.digit : '–';
  $('confidence').textContent = data ? pct(data.confidence) : '–';
  rows.forEach((row, i) => {
    const p = data?.probabilities[i] ?? 0;
    row.querySelector('.fill').style.width = (100 * p) + '%';
    row.querySelector('.percent').textContent = data ? pct(p) : '—';
    row.classList.toggle('winner', i === data?.digit);
  });
}

function message(text = '') {
  $('message').hidden = !text;
  $('message').textContent = text;
}

function refresh() {
  if (frame) cancelAnimationFrame(frame);
  frame = null;
  input = MnistPreprocess.fromCanvas(canvas);
  const image = preview.createImageData(28, 28);
  input.pixels.forEach((value, i) => {
    const j = 4 * i;
    image.data[j] = image.data[j+1] = image.data[j+2] = value;
    image.data[j+3] = 255;
  });
  preview.putImageData(image, 0, 0);
  $('canvas-hint').hidden = !input.isBlank;
  $('undo-btn').disabled = $('clear-btn').disabled = strokes.length === 0;
}

function resetPrediction() {
  busy = false;
  button.disabled = false;
  button.lastElementChild.textContent = '开始识别';
  message();
  showResult();
}

function point(e) {
  const rect = canvas.getBoundingClientRect();
  return [(e.clientX - rect.left) * canvas.width / rect.width,
          (e.clientY - rect.top) * canvas.height / rect.height];
}

function ink(from, to, width) {
  ctx.beginPath();
  ctx.lineCap = ctx.lineJoin = 'round';
  ctx.lineWidth = width;
  ctx.strokeStyle = ctx.fillStyle = '#203954';
  if (!from) {
    ctx.arc(...to, width / 2, 0, 2 * Math.PI);
    ctx.fill();
  } else {
    ctx.moveTo(...from);
    ctx.lineTo(...to);
    ctx.stroke();
  }
}

function redraw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const { points, width } of strokes) {
    points.forEach((p, i) => ink(points[i-1], p, width));
  }
  resetPrediction();
  refresh();
}

canvas.onpointerdown = e => {
  if (pointer !== null || e.button !== 0) return;
  e.preventDefault();
  pointer = e.pointerId;
  canvas.setPointerCapture(pointer);
  resetPrediction();
  strokes.push({points: [], width: Number(brush.value)});
  extend(e);
};

function extend(e) {
  const {points, width} = strokes.at(-1);
  const p = point(e);
  ink(points.at(-1), p, width);
  points.push(p);
  frame ??= requestAnimationFrame(refresh);
}

canvas.onpointermove = e => {
  if (e.pointerId !== pointer) return;
  const samples = e.getCoalescedEvents?.();
  for (const sample of samples?.length ? samples : [e]) extend(sample);
};

canvas.onpointerup = canvas.onpointercancel = canvas.onlostpointercapture = e => {
  if (e.pointerId !== pointer) return;
  if (e.type === 'pointerup') extend(e);
  pointer = null;
  refresh();
};

brush.oninput = () => {
  $('brush-value').value = brush.value + ' px';
  brush.style.setProperty('--value', 100 * (brush.value - brush.min) / (brush.max - brush.min) + '%');
};
$('undo-btn').onclick = () => {
  if (pointer !== null) return;
  strokes.pop();
  redraw();
};
$('clear-btn').onclick = () => {
  if (pointer !== null) return;
  strokes.length = 0;
  redraw();
};

const offline = '推理引擎未能启动，请刷新页面重试。';
function setStatus(state, reason) {
  $('status').textContent = state === 'ready' ? '模型已就绪'
    : state === 'loading' ? '加载模型…' : '模型未就绪';
  $('status').classList.toggle('off', state !== 'ready');
  $('status').title = reason || '浏览器内置 BP 神经网络 · 784 → 128 → 10';
}

async function health() {
  const version = ++healthVersion;
  setStatus('loading');
  try {
    await MnistModel.ready();
    if (version !== healthVersion) return;
    setStatus('ready');
  } catch (error) {
    if (version !== healthVersion) return;
    setStatus('failed', error.message);
    message(error.message || offline);
  }
}

button.onclick = () => {
  if (busy || pointer !== null) return;
  refresh();
  if (input.isBlank) return message('请先在画板上写一个 0 到 9 的数字。');
  healthVersion++;
  busy = true;
  button.disabled = true;
  button.lastElementChild.textContent = '正在识别…';
  try {
    const data = MnistModel.predict(input.pixels);
    setStatus('ready');
    showResult(data);
    message();
    if (matchMedia('(max-width: 715px)').matches) {
      document.querySelector('.results').scrollIntoView({block: 'nearest'});
    }
    records.unshift({
      data, strokes: strokes.slice(), thumbnail: canvas.toDataURL(),
      time: new Date().toLocaleTimeString('zh-CN', {hour12:false})
    });
    if (records.length > 20) records.pop();
  } catch (error) {
    setStatus('failed', error.message);
    message('识别失败：' + (error.message || '模型未能给出结果'));
  } finally {
    busy = false;
    button.disabled = false;
    button.lastElementChild.textContent = '开始识别';
  }
};

function openPanel(id, title) {
  if (pointer !== null) return;
  for (const name of ['gallery','guide','records']) $(name).hidden = name !== id;
  $('modal-title').textContent = title;
  modal.showModal();
}
$('close-btn').onclick = () => modal.close();
modal.onclick = e => {
  const r = modal.getBoundingClientRect();
  if (e.target === modal && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) modal.close();
};
$('help-btn').onclick = () => openPanel('guide','使用说明');
$('gallery-btn').onclick = () => openPanel('gallery','更换插画');
$('history-btn').onclick = () => {
  renderRecords();
  openPanel('records','识别记录');
};
$('forget').onclick = () => {
  records.length = 0;
  renderRecords();
};

function renderRecords() {
  $('entries').replaceChildren();
  $('forget').disabled = !records.length;
  if (!records.length) $('entries').innerHTML = '<p>暂无记录，识别一次数字后会显示在这里。</p>';
  for (const record of records) {
    const el = document.createElement('button');
    el.innerHTML = '<img alt=""><span></span><span></span><small></small>';
    el.querySelector('img').src = record.thumbnail;
    el.children[1].textContent = '数字 ' + record.data.digit;
    el.children[2].textContent = pct(record.data.confidence);
    el.children[3].textContent = record.time;
    el.title = '恢复本次笔迹和结果';
    el.onclick = () => {
      strokes.splice(0, strokes.length, ...record.strokes);
      redraw();
      showResult(record.data);
      modal.close();
    };
    $('entries').append(el);
  }
}

const artworks = [
  ['violet.webp', '湖畔来信']
];
function choose(index) {
  const [file, name] = artworks[index];
  $('illustration').src = 'art/' + file;
  $('illustration').alt = name;
  $('cover').classList.toggle('official', index !== 0);
  Array.from($('choices').children).forEach((el, i) => el.setAttribute('aria-pressed', i === index));
  try { localStorage.setItem('violetArt', file); } catch {}
}
artworks.forEach(([file, name], i) => {
  const el = document.createElement('button');
  const img = new Image();
  img.alt = '';
  img.loading = 'lazy';
  img.decoding = 'async';
  img.src = 'art/' + file;
  img.onerror = () => { el.hidden = true; };
  el.append(img, name);
  el.onclick = () => { choose(i); modal.close(); };
  $('choices').append(el);
});
// One cover means nothing to choose: keep the button out of the layout.
if (artworks.length < 2) $('gallery-btn').hidden = true;
$('illustration').onerror = () => {
  if ($('cover').classList.contains('official')) choose(0);
};
let saved;
try { saved = localStorage.getItem('violetArt'); } catch {}
choose(Math.max(0, artworks.findIndex(([file]) => file === saved)));

document.addEventListener('keydown', e => {
  if (modal.open || e.repeat) return;
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    $('undo-btn').click();
  }
  if (e.key === 'Enter' && !e.target.closest('button')) button.click();
});
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) health();
});
refresh();
showResult();
health();

