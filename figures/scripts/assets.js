const sharp = require('sharp');
const React = require('react');
const RDS = require('react-dom/server');
const md = require('react-icons/md');
const fa = require('react-icons/fa');
const OUT = __dirname + '/assets/';
const FONT = "DejaVu Sans, Liberation Sans, Arial, sans-serif";

// ---------- schematic CCTV plaza (original artwork, no dataset imagery) ----------
function person(x, y, shirt, pants, k = 1) {
  const h = (46 + (y - 170) * 0.42) * k;      // perspective height
  const w = h * 0.30;
  const head = h * 0.11;
  const legH = h * 0.42, torsoH = h * 0.36;
  return `
  <ellipse cx="${x}" cy="${y}" rx="${w*0.85}" ry="${h*0.05}" fill="#000" opacity="0.18"/>
  <rect x="${x - w*0.42}" y="${y - legH}" width="${w*0.36}" height="${legH}" rx="${w*0.1}" fill="${pants}"/>
  <rect x="${x + w*0.06}" y="${y - legH}" width="${w*0.36}" height="${legH}" rx="${w*0.1}" fill="${pants}"/>
  <rect x="${x - w*0.55}" y="${y - legH - torsoH}" width="${w*1.1}" height="${torsoH + 2}" rx="${w*0.28}" fill="${shirt}"/>
  <circle cx="${x}" cy="${y - legH - torsoH - head*0.95}" r="${head}" fill="#E8B796"/>`;
}
function personBox(x, y, k = 1) {
  const h = (46 + (y - 170) * 0.42) * k, w = h * 0.30;
  return { x: x - w*0.75, y: y - h - 4, w: w*1.5, h: h + 8 };
}
function bag(x, y, s = 1) {
  const w = 44*s, h = 34*s;
  return `<ellipse cx="${x}" cy="${y}" rx="${w*0.7}" ry="${h*0.16}" fill="#000" opacity="0.2"/>
  <rect x="${x - w/2}" y="${y - h}" width="${w}" height="${h}" rx="${w*0.22}" fill="#374151"/>
  <rect x="${x - w*0.32}" y="${y - h*0.62}" width="${w*0.64}" height="${h*0.28}" rx="${w*0.08}" fill="#4B5563"/>
  <path d="M ${x - w*0.22} ${y - h} q ${w*0.22} ${-h*0.42} ${w*0.44} 0" stroke="#1F2937" stroke-width="${3*s}" fill="none"/>`;
}
function bagBox(x, y, s = 1) { const w = 44*s, h = 34*s; return { x: x - w*0.62, y: y - h - 14*s, w: w*1.24, h: h + 18*s }; }

function base(extra = '', { rec = false, dim = 0 } = {}) {
  let tiles = '';
  for (let i = -9; i <= 9; i++) tiles += `<line x1="480" y1="150" x2="${480 + i*210}" y2="560" stroke="#C4CBD3" stroke-width="2"/>`;
  [165, 185, 212, 247, 292, 350, 425, 520].forEach(y => tiles += `<line x1="0" y1="${y}" x2="960" y2="${y}" stroke="#C4CBD3" stroke-width="2"/>`);
  let win = '';
  for (let r = 0; r < 2; r++) for (let c = 0; c < 14; c++) win += `<rect x="${24 + c*68}" y="${28 + r*54}" width="46" height="32" rx="3" fill="#7F8B98"/>`;
  return `
  <rect width="960" height="540" fill="#D9DEE3"/>
  <rect width="960" height="150" fill="#9CA7B3"/>${win}
  <rect y="146" width="960" height="8" fill="#6E7A87"/>
  <polygon points="0,154 150,154 0,330" fill="#B9C1CA"/><polygon points="960,154 810,154 960,330" fill="#B9C1CA"/>
  <circle cx="90" cy="170" r="52" fill="#6F9A7C"/><circle cx="880" cy="176" r="46" fill="#6F9A7C"/>
  <rect x="86" y="196" width="8" height="40" fill="#5B6770"/><rect x="876" y="198" width="8" height="38" fill="#5B6770"/>
  ${tiles}${extra}
  ${rec ? `<rect x="0" y="0" width="960" height="46" fill="#111827" opacity="0.55"/>
  <circle cx="34" cy="23" r="9" fill="#EF4444"/><text x="54" y="32" font-family="${FONT}" font-size="26" font-weight="700" fill="#fff">CAM 02</text>
  <text x="930" y="32" text-anchor="end" font-family="${FONT}" font-size="24" fill="#fff">14:32:08</text>` : ''}
  ${dim ? `<rect width="960" height="540" fill="#fff" opacity="${dim}"/>` : ''}`;
}
const svg = (inner, w = 960, h = 540) => `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${inner}</svg>`;

// positions: frame t0 and t1 (a few moments later)
const P0 = [ {x:250,y:470,s:'#3B82F6',p:'#1E3A8A'}, {x:560,y:410,s:'#F59E0B',p:'#7C2D12'}, {x:720,y:330,s:'#10B981',p:'#134E4A'}, {x:400,y:300,s:'#A855F7',p:'#4C1D95'} ];
const P1 = [ {x:330,y:480,s:'#3B82F6',p:'#1E3A8A'}, {x:600,y:416,s:'#F59E0B',p:'#7C2D12'}, {x:690,y:338,s:'#10B981',p:'#134E4A'}, {x:440,y:306,s:'#A855F7',p:'#4C1D95'} ];
const BAG = { x: 640, y: 470 };
const IDC = ['#2563EB', '#D97706', '#7C3AED', '#DB2777'];
const people = P => P.map(q => person(q.x, q.y, q.s, q.p)).join('');
const box = (b, c, label, sw = 5) => `<rect x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" fill="none" stroke="${c}" stroke-width="${sw}" rx="3"/>
  ${label ? `<rect x="${b.x - 2}" y="${b.y - 30}" width="${Math.max(78, label.length*15 + 18)}" height="30" fill="${c}" rx="3"/><text x="${b.x + 8}" y="${b.y - 8}" font-family="${FONT}" font-size="22" font-weight="700" fill="#fff">${label}</text>` : ''}`;

async function png(name, s, w = 960, h = 540, density = 144) {
  await sharp(Buffer.from(s), { density }).png().toFile(OUT + name);
}

(async () => {
  // 1 stream frame
  await png('stream.png', svg(base(people(P0) + bag(BAG.x, BAG.y), { rec: true })));

  // 2 detection
  let d = people(P0) + bag(BAG.x, BAG.y);
  P0.forEach(q => d += box(personBox(q.x, q.y), '#16A34A', ''));
  d += box(bagBox(BAG.x, BAG.y), '#DC2626', '');
  // labels only on two boxes (keeps it clean)
  const b0 = personBox(P0[1].x, P0[1].y), bb = bagBox(BAG.x, BAG.y);
  d += `<rect x="${b0.x-2}" y="${b0.y-34}" width="108" height="34" fill="#16A34A" rx="3"/><text x="${b0.x+8}" y="${b0.y-9}" font-family="${FONT}" font-size="25" font-weight="700" fill="#fff">person</text>`;
  d += `<rect x="${bb.x-2}" y="${bb.y+bb.h+2}" width="72" height="34" fill="#DC2626" rx="3"/><text x="${bb.x+8}" y="${bb.y+bb.h+28}" font-family="${FONT}" font-size="25" font-weight="700" fill="#fff">bag</text>`;
  await png('detect.png', svg(base(d)));

  // 3 tracking: trails + id boxes
  let t = '';
  P0.forEach((q, i) => {
    const q1 = P1[i];
    t += `<path d="M ${q.x} ${q.y} L ${(q.x+q1.x)/2} ${(q.y+q1.y)/2+4} L ${q1.x} ${q1.y}" stroke="${IDC[i]}" stroke-width="6" stroke-dasharray="14 9" fill="none" stroke-linecap="round" opacity="0.95"/>`;
  });
  t += people(P1) + bag(BAG.x, BAG.y);
  P1.forEach((q, i) => {
    const b = personBox(q.x, q.y);
    t += box(b, IDC[i], '');
    t += `<rect x="${b.x-2}" y="${b.y-32}" width="64" height="32" fill="${IDC[i]}" rx="3"/><text x="${b.x+8}" y="${b.y-8}" font-family="${FONT}" font-size="24" font-weight="700" fill="#fff">ID ${i+1}</text>`;
  });
  const bx = bagBox(BAG.x, BAG.y);
  t += box(bx, '#DC2626', '');
  t += `<rect x="${bx.x-2}" y="${bx.y-32}" width="64" height="32" fill="#DC2626" rx="3"/><text x="${bx.x+8}" y="${bx.y-8}" font-family="${FONT}" font-size="24" font-weight="700" fill="#fff">ID 5</text>`;
  await png('track.png', svg(base(t)));

  // 4 crops: four portrait tiles with track colours
  const tile = (x, c, inner) => `<g transform="translate(${x},20)"><rect width="214" height="500" rx="8" fill="#E5E9ED" stroke="${c}" stroke-width="8"/>
    <clipPath id="c${x}"><rect width="214" height="500" rx="8"/></clipPath><g clip-path="url(#c${x})"><rect width="214" height="330" fill="#9CA7B3"/><rect y="330" width="214" height="170" fill="#D9DEE3"/>${inner}</g></g>`;
  const big = (shirt, pants) => person(107, 470, shirt, pants, 1).replace(/./s, m => m); // placeholder (scaled below)
  const scaled = (shirt, pants) => `<g transform="translate(107,470) scale(2.35) translate(-107,-470)">${person(107, 470, shirt, pants, 0.56)}</g>`;
  let c = '';
  c += tile(22, IDC[0], scaled('#3B82F6', '#1E3A8A'));
  c += tile(262, IDC[1], scaled('#F59E0B', '#7C2D12'));
  c += tile(502, IDC[2], scaled('#10B981', '#134E4A'));
  c += tile(742, '#DC2626', `<g transform="translate(107,420) scale(3.3) translate(-107,-420)">${bag(107, 420)}</g>`);
  await png('crops.png', svg(`<rect width="960" height="540" fill="#fff"/>${c}`));

  // 5 evidence: top frame with attribution glow on key object + box
  const kb = personBox(P1[1].x, P1[1].y);
  const glow = `<defs><radialGradient id="g"><stop offset="0" stop-color="#EF4444" stop-opacity="0.85"/><stop offset="0.55" stop-color="#F59E0B" stop-opacity="0.45"/><stop offset="1" stop-color="#F59E0B" stop-opacity="0"/></radialGradient></defs>
    <ellipse cx="${kb.x + kb.w/2}" cy="${kb.y + kb.h/2}" rx="${kb.w*1.4}" ry="${kb.h*0.9}" fill="url(#g)"/>`;
  let e = people(P1) + bag(BAG.x, BAG.y) + glow + box(kb, '#fff', '', 6);
  await png('evidence.png', svg(base(e)));

  // 6 grad-cam style: diffuse patches, mostly background / frame border
  const hm = `<defs>
   <radialGradient id="h1"><stop offset="0" stop-color="#EF4444" stop-opacity="0.9"/><stop offset="0.5" stop-color="#FACC15" stop-opacity="0.55"/><stop offset="1" stop-color="#22D3EE" stop-opacity="0"/></radialGradient></defs>
   <rect width="960" height="540" fill="#1E3A8A" opacity="0.28"/>
   <ellipse cx="200" cy="60" rx="230" ry="110" fill="url(#h1)"/><ellipse cx="560" cy="50" rx="170" ry="90" fill="url(#h1)" opacity="0.8"/>
   <ellipse cx="860" cy="110" rx="150" ry="100" fill="url(#h1)" opacity="0.7"/><ellipse cx="470" cy="300" rx="120" ry="80" fill="url(#h1)" opacity="0.35"/>`;
  await png('gradcam.png', svg(base(people(P1) + bag(BAG.x, BAG.y) + hm)));

  // 7 deletion curve (object-ordered vs random)
  const curve = `<rect width="960" height="312" fill="#fff"/>
   <line x1="60" y1="20" x2="60" y2="270" stroke="#6B7280" stroke-width="5"/><line x1="60" y1="270" x2="920" y2="270" stroke="#6B7280" stroke-width="5"/>
   <path d="M 60 50 C 200 52, 260 120, 420 200 S 760 258, 920 262" stroke="#047857" stroke-width="12" fill="none" stroke-linecap="round"/>
   <path d="M 60 50 C 300 62, 600 90, 920 130" stroke="#9CA3AF" stroke-width="10" stroke-dasharray="22 16" fill="none" stroke-linecap="round"/>
   <circle cx="420" cy="200" r="15" fill="#047857"/>`;
  await png('deletion.png', svg(curve, 960, 312));

  // 8 gauge
  const g = `<defs><linearGradient id="gg" x1="0" x2="1"><stop offset="0" stop-color="#22C55E"/><stop offset="0.55" stop-color="#F59E0B"/><stop offset="1" stop-color="#DC2626"/></linearGradient></defs>
   <path d="M 40 190 A 140 140 0 0 1 320 190" stroke="url(#gg)" stroke-width="34" fill="none" stroke-linecap="round"/>
   <line x1="180" y1="190" x2="262" y2="104" stroke="#111827" stroke-width="12" stroke-linecap="round"/><circle cx="180" cy="190" r="20" fill="#111827"/>
   <line x1="180" y1="30" x2="180" y2="66" stroke="#111827" stroke-width="7" stroke-dasharray="1 0"/>`;
  await png('gauge.png', svg(g, 360, 220));

  // 9 attribution mini-bars image (drawn as svg for crispness)
  const bars = [[0.95, IDC[1]], [0.55, IDC[0]], [0.28, IDC[3]], [0.12, IDC[2]]];
  let bs = '<rect width="960" height="312" fill="#fff"/>';
  bars.forEach(([v, col], i) => { bs += `<circle cx="38" cy="${48 + i*72}" r="22" fill="${col}"/><rect x="90" y="${24 + i*72}" width="${780*v}" height="48" rx="10" fill="${col}" opacity="0.9"/>`; });
  await png('bars.png', svg(bs, 960, 312));

  // icons
  const icon = async (name, Comp, color) => {
    const s = RDS.renderToStaticMarkup(React.createElement(Comp, { color: '#' + color, size: '512' }));
    await sharp(Buffer.from(s)).png().toFile(OUT + name + '.png');
  };
  await icon('enc_s', md.MdHub, '4338CA'); await icon('enc_o', md.MdHub, '4338CA');
  await icon('aug', md.MdAutoFixHigh, 'C2410C'); await icon('clf', md.MdTune, 'C2410C');
  await icon('alert', md.MdNotificationsActive, 'C2410C');
  await icon('snow', fa.FaSnowflake, '4338CA');
  await icon('e1', md.MdGroups, '475569'); await icon('e2', md.MdLandscape, '475569');
  await icon('e3', md.MdRule, '475569'); await icon('e4', md.MdSpeed, '475569');
  console.log('assets ok');
})();
