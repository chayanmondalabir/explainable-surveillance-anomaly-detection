const pptxgen = require('pptxgenjs');
const A = __dirname + '/assets/';
const pres = new pptxgen();
pres.defineLayout({ name: 'FIG', width: 10, height: 6.85 });
pres.layout = 'FIG';
pres.title = 'Pipeline architecture';
const s = pres.addSlide();
s.background = { color: 'FFFFFF' };

const F = 'Arial', INK = '1F2937', MUTE = '4B5563', ARW = '475569';
const L = {
  A: { c: '0E7490', t: 'EAF6F9', name: 'PERCEPTION' },
  B: { c: '4338CA', t: 'EEEFFC', name: 'ENCODING' },
  C: { c: 'C2410C', t: 'FDF0E8', name: 'DECISION' },
  D: { c: '047857', t: 'E8F5EF', name: 'EXPLANATION' },
  E: { c: '475569', t: 'EFF2F6', name: 'EVALUATION' },
};
const X0 = 0.68, CW = 1.95, GAP = 0.4;
const cx = i => X0 + i * (CW + GAP);

// layer panels --------------------------------------------------------------
const rows = {};
let y = 0.1;
[['A', 1.66], ['B', 0.98], ['C', 0.98], ['D', 1.32], ['E', 0.86]].forEach(([k, h]) => {
  rows[k] = { y, h, by: y + 0.08, bh: h - 0.16 };
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.15, y, w: 9.7, h, rectRadius: 0.1, fill: { color: L[k].t }, line: { color: L[k].t, width: 0.5 }, objectName: 'Panel ' + L[k].name });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.15, y, w: 0.38, h, rectRadius: 0.1, fill: { color: L[k].c }, line: { color: L[k].c, width: 0.5 }, objectName: 'Tab ' + L[k].name });
  s.addText(L[k].name, { x: 0.15, y, w: 0.38, h, vert: 'vert270', align: 'center', valign: 'middle', fontFace: F, fontSize: 8.5, bold: true, color: 'FFFFFF', margin: 0, isTextBox: true });
  y += h + 0.14;
});

// helpers -------------------------------------------------------------------
const shadow = () => ({ type: 'outer', blur: 3, offset: 1, angle: 90, color: '000000', opacity: 0.14 });
function block(i, k, { w = CW, dashed = false, span = 1 } = {}) {
  const r = rows[k], x = cx(i), ww = span === 2 ? 2 * CW + GAP : w;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: r.by, w: ww, h: r.bh, rectRadius: 0.07, fill: { color: 'FFFFFF' }, line: { color: L[k].c, width: 1.1, dashType: dashed ? 'dash' : 'solid' }, shadow: dashed ? undefined : shadow(), objectName: 'Block' });
  return { x, y: r.by, w: ww, h: r.bh };
}
const title = (b, t, o = {}) => s.addText(t, { x: b.x + 0.05, y: b.y + (o.dy ?? 0.05), w: b.w - 0.1, h: 0.24, fontFace: F, fontSize: 11, bold: true, color: INK, align: o.align || 'center', valign: 'middle', margin: 0, isTextBox: true });
const cap = (b, t, dy, o = {}) => s.addText(t, { x: b.x + 0.05, y: b.y + dy, w: b.w - 0.1, h: o.h || 0.2, fontFace: F, fontSize: 9.5, color: MUTE, align: o.align || 'center', valign: 'middle', margin: 0, isTextBox: true });
const img = (f, x, y, w, h, name) => s.addImage({ path: A + f, x, y, w, h, altText: name || f });
function arrow(x1, y1, x2, y2, { dash = false, color = ARW } = {}) {
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1, line: { color, width: 1.6, endArrowType: 'triangle', dashType: dash ? 'dash' : 'solid' } });
}
const midY = b => b.y + b.h / 2, midX = b => b.x + b.w / 2;
// photo frame: image with thin border
function photo(file, b, dy, w, h) {
  const x = b.x + (b.w - w) / 2, yy = b.y + dy;
  img(file, x, yy, w, h);
  s.addShape(pres.shapes.RECTANGLE, { x, y: yy, w, h, fill: { type: 'none' }, line: { color: 'C3CAD2', width: 0.75 } });
}

// ---------- A. PERCEPTION --------------------------------------------------
const a1 = block(0, 'A'), a2 = block(1, 'A'), a3 = block(2, 'A'), a4 = block(3, 'A');
title(a1, 'CCTV video stream');
// stacked-frame effect
[0.08, 0.04].forEach(d => s.addShape(pres.shapes.RECTANGLE, { x: a1.x + (a1.w - 1.6) / 2 + d, y: a1.y + 0.38 - d, w: 1.6, h: 0.9, fill: { color: 'FFFFFF' }, line: { color: 'AAB3BD', width: 0.75 } }));
photo('stream.png', a1, 0.38, 1.6, 0.9);
cap(a1, '16 sampled frames per clip', 1.29, { h: 0.18 });
title(a2, 'Object detection'); photo('detect.png', a2, 0.38, 1.6, 0.9); cap(a2, 'YOLO11n (COCO-pretrained)', 1.29, { h: 0.18 });
title(a3, 'Multi-object tracking'); photo('track.png', a3, 0.38, 1.6, 0.9); cap(a3, 'DeepSORT or IoU tracker', 1.29, { h: 0.18 });
title(a4, 'Tracked object crops'); photo('crops.png', a4, 0.38, 1.6, 0.9); cap(a4, 'Matched to confirmed tracks', 1.29, { h: 0.18 });
[[a1, a2], [a2, a3], [a3, a4]].forEach(([p, q]) => arrow(p.x + p.w, midY(p), q.x, midY(q)));

// ---------- B. REPRESENTATION ----------------------------------------------
const b1 = block(0, 'B'), b4 = block(3, 'B'), bf = block(1, 'B', { span: 2 });
function encoder(b, ic, t, sub) {
  img(ic + '.png', b.x + 0.12, b.y + 0.19, 0.44, 0.44, 'encoder icon');
  s.addText(t, { x: b.x + 0.64, y: b.y + 0.08, w: 1.25, h: 0.26, fontFace: F, fontSize: 11, bold: true, color: INK, valign: 'middle', margin: 0, isTextBox: true });
  s.addText(sub, { x: b.x + 0.64, y: b.y + 0.34, w: 1.25, h: 0.2, fontFace: F, fontSize: 9.5, color: MUTE, valign: 'middle', margin: 0, isTextBox: true });
  img('snow.png', b.x + 0.64, b.y + 0.55, 0.14, 0.14, 'frozen');
  s.addText('frozen weights', { x: b.x + 0.82, y: b.y + 0.53, w: 1.05, h: 0.18, fontFace: F, fontSize: 9.5, color: MUTE, valign: 'middle', margin: 0, isTextBox: true });
}
encoder(b1, 'enc_s', 'Scene encoder', 'CLIP ViT-B/16');
encoder(b4, 'enc_o', 'Object encoder', 'same CLIP ViT-B/16');
title(bf, 'Mean + std pooling and concatenation');
const barX = bf.x + 0.45, barW = bf.w - 0.9, barY = bf.y + 0.36;
s.addShape(pres.shapes.RECTANGLE, { x: barX, y: barY, w: barW / 2, h: 0.22, fill: { color: '4338CA' }, line: { color: 'FFFFFF', width: 1 } });
s.addShape(pres.shapes.RECTANGLE, { x: barX + barW / 2, y: barY, w: barW / 2, h: 0.22, fill: { color: '0E7490' }, line: { color: 'FFFFFF', width: 1 } });
s.addText('scene  1536', { x: barX, y: barY, w: barW / 2, h: 0.22, fontFace: F, fontSize: 9.5, bold: true, color: 'FFFFFF', align: 'center', valign: 'middle', margin: 0, isTextBox: true });
s.addText('objects  1536', { x: barX + barW / 2, y: barY, w: barW / 2, h: 0.22, fontFace: F, fontSize: 9.5, bold: true, color: 'FFFFFF', align: 'center', valign: 'middle', margin: 0, isTextBox: true });
cap(bf, 'Clip feature vector (3072-d)', 0.6);
arrow(a1.x + a1.w / 2, a1.y + a1.h, b1.x + b1.w / 2, b1.y);
arrow(a4.x + a4.w / 2, a4.y + a4.h, b4.x + b4.w / 2, b4.y);
arrow(b1.x + b1.w, midY(b1), bf.x, midY(bf));
arrow(b4.x, midY(b4), bf.x + bf.w, midY(bf));

// ---------- C. DECISION -----------------------------------------------------
const c1 = block(0, 'C', { dashed: true }), c2 = block(1, 'C'), c3 = block(2, 'C'), c4 = block(3, 'C');
function iconBlock(b, ic, t, sub, sub2) {
  img(ic + '.png', b.x + 0.12, b.y + 0.19, 0.44, 0.44, 'icon');
  s.addText(t, { x: b.x + 0.64, y: b.y + 0.1, w: 1.27, h: 0.26, fontFace: F, fontSize: 11, bold: true, color: INK, valign: 'middle', margin: 0, isTextBox: true });
  s.addText(sub, { x: b.x + 0.64, y: b.y + 0.37, w: 1.27, h: 0.34, fontFace: F, fontSize: 9.5, color: MUTE, valign: 'top', margin: 0, isTextBox: true });
}
iconBlock(c1, 'aug', 'Augmentation', 'training only: bars, timestamp, border');
iconBlock(c2, 'clf', 'Linear classifier', 'class-balanced logistic regression');
// anomaly score with gauge
s.addText('Anomaly score', { x: c3.x + 0.12, y: c3.y + 0.1, w: 1.2, h: 0.26, fontFace: F, fontSize: 11, bold: true, color: INK, valign: 'middle', margin: 0, isTextBox: true });
s.addText('threshold at zero', { x: c3.x + 0.12, y: c3.y + 0.37, w: 1.0, h: 0.34, fontFace: F, fontSize: 9.5, color: MUTE, valign: 'top', margin: 0, isTextBox: true });
img('gauge.png', c3.x + 1.28, c3.y + 0.2, 0.6, 0.37, 'gauge');
iconBlock(c4, 'alert', 'Clip-level alert', 'normal or anomaly, with explanation');
arrow(bf.x + CW / 2, bf.y + bf.h, c2.x + c2.w / 2, c2.y);
arrow(c1.x + c1.w, midY(c1), c2.x, midY(c2), { dash: true });
arrow(c2.x + c2.w, midY(c2), c3.x, midY(c3));
arrow(c3.x + c3.w, midY(c3), c4.x, midY(c4));

// ---------- D. EXPLANATION --------------------------------------------------
const d1 = block(0, 'D', { dashed: true }), d2 = block(1, 'D'), d3 = block(2, 'D'), d4 = block(3, 'D');
title(d1, 'Grad-CAM'); photo('gradcam.png', d1, 0.32, 0.92, 0.52); cap(d1, 'comparison only', 0.9);
title(d2, 'Score attribution'); photo('bars.png', d2, 0.32, 1.6, 0.52); cap(d2, 'score split, leave-one-out', 0.9);
title(d3, 'Evidence view'); photo('evidence.png', d3, 0.32, 0.92, 0.52); cap(d3, 'top frames and key objects', 0.9);
title(d4, 'Deletion test'); photo('deletion.png', d4, 0.32, 1.6, 0.52); cap(d4, 'faithfulness check', 0.9);
arrow(c2.x + c2.w / 2, c2.y + c2.h, d2.x + d2.w / 2, d2.y);
arrow(d2.x, midY(d2), d1.x + d1.w, midY(d1), { dash: true });
arrow(d2.x + d2.w, midY(d2), d3.x, midY(d3));
arrow(d3.x + d3.w, midY(d3), d4.x, midY(d4));

// ---------- E. EVALUATION ---------------------------------------------------
[['e1', 'Grouped 5-fold CV', 'UCF-Crime, 340 clips'], ['e2', 'Scene hold-out', 'ShanghaiTech scenes'], ['e3', 'Shortcut probes', 'bars, timestamp, border'], ['e4', 'Speed benchmark', 'real-time factor, stride']].forEach(([ic, t, sub], i) => {
  const b = block(i, 'E');
  img(ic + '.png', b.x + 0.1, b.y + 0.18, 0.34, 0.34, 'icon');
  s.addText(t, { x: b.x + 0.52, y: b.y + 0.13, w: 1.4, h: 0.24, fontFace: F, fontSize: 11, bold: true, color: INK, valign: 'middle', margin: 0, isTextBox: true });
  s.addText(sub, { x: b.x + 0.52, y: b.y + 0.36, w: 1.75, h: 0.2, fontFace: F, fontSize: 9.5, color: MUTE, valign: 'middle', margin: 0, isTextBox: true });
});

// ---------- legend ----------------------------------------------------------
const ly = rows.E.y + rows.E.h + 0.1;
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.7, y: ly + 0.02, w: 0.3, h: 0.16, rectRadius: 0.03, fill: { color: 'FFFFFF' }, line: { color: ARW, width: 1, dashType: 'dash' } });
s.addText('training-only or comparison-only component', { x: 1.08, y: ly, w: 3.2, h: 0.2, fontFace: F, fontSize: 9.5, color: MUTE, valign: 'middle', margin: 0, isTextBox: true });
img('snow.png', 4.55, ly + 0.03, 0.14, 0.14, 'frozen');
s.addText('frozen pretrained weights (no fine-tuning)', { x: 4.77, y: ly, w: 3.2, h: 0.2, fontFace: F, fontSize: 9.5, color: MUTE, valign: 'middle', margin: 0, isTextBox: true });

pres.writeFile({ fileName: './pipeline_architecture.pptx' }).then(() => console.log('written'));
