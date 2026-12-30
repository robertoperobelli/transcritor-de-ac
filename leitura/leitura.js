// Primeira leitura automática. Roda inteira no computador de quem abre a página:
// este programa só BAIXA os modelos; nada da gravação sai daqui.
// Vozes: pyannote segmentation 3.0 (MIT). Fala: NVIDIA FastConformer pt (CC BY-NC 4.0). Conversões: k2-fsa/sherpa-onnx.
const SR = 16000, PASSO = 270 / SR;

/* ---------- preparo do som para o leitor de português (80 faixas mel) ---------- */
const N = 512, JAN = 400, SALTO = 160;
const COS = new Float64Array(N / 2), SEN = new Float64Array(N / 2);
for (let i = 0; i < N / 2; i++) { COS[i] = Math.cos(2 * Math.PI * i / N); SEN[i] = Math.sin(2 * Math.PI * i / N); }
function fft(re, im) {
  for (let i = 1, j = 0; i < N; i++) {
    let b = N >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let l = 2; l <= N; l <<= 1) for (let i = 0; i < N; i += l) for (let k = 0; k < l / 2; k++) {
    const p = k * N / l, a = i + k, b = a + l / 2;
    const r = re[b] * COS[p] + im[b] * SEN[p], m = im[b] * COS[p] - re[b] * SEN[p];
    re[b] = re[a] - r; im[b] = im[a] - m; re[a] += r; im[a] += m;
  }
}
const mel = f => f < 1000 ? f * 3 / 200 : 15 + Math.log(f / 1000) * 27 / Math.log(6.4);
const hz = m => m < 15 ? m * 200 / 3 : 1000 * Math.exp((m - 15) * Math.log(6.4) / 27);
const FAIXAS = (() => {
  const M = mel(SR / 2), c = Array.from({ length: 82 }, (_, i) => hz(M * i / 81));
  return Array.from({ length: 80 }, (_, i) => {
    const w = new Float64Array(N / 2 + 1), [a, b, d] = c.slice(i, i + 3);
    for (let k = 0; k <= N / 2; k++) { const f = k * SR / N; w[k] = Math.max(0, Math.min((f - a) / (b - a), (d - f) / (d - b))) * 2 / (d - a); }
    return w;
  });
})();
export function fbank(x) {
  const T = Math.floor((x.length + SALTO / 2) / SALTO), S = new Float32Array(80 * T), q = new Float64Array(JAN);
  const re = new Float64Array(N), im = new Float64Array(N), P = new Float64Array(N / 2 + 1);
  for (let t = 0; t < T; t++) {
    const ini = SALTO * t + SALTO / 2 - JAN / 2;
    for (let i = 0; i < JAN; i++) { let j = ini + i; while (j < 0 || j >= x.length) j = j < 0 ? -j - 1 : 2 * x.length - 1 - j; q[i] = x[j]; }
    for (let i = JAN - 1; i > 0; i--) q[i] -= .97 * q[i - 1]; q[0] -= .97 * q[0];
    re.fill(0); im.fill(0); for (let i = 0; i < JAN; i++) re[i] = q[i] * (.5 - .5 * Math.cos(2 * Math.PI * i / (JAN - 1)));
    fft(re, im); for (let k = 0; k <= N / 2; k++) P[k] = re[k] ** 2 + im[k] ** 2;
    for (let m = 0; m < 80; m++) { let s = 0; const w = FAIXAS[m]; for (let k = 0; k <= N / 2; k++) s += w[k] * P[k]; S[m * T + t] = Math.log(Math.max(s, 1.1920929e-7)); }
  }
  return { S, T };
}
function normalizar({ S, T }) {
  for (let m = 0; m < 80; m++) {
    let a = 0, v = 0; for (let t = 0; t < T; t++) a += S[m * T + t]; a /= T;
    for (let t = 0; t < T; t++) v += (S[m * T + t] - a) ** 2; v = Math.sqrt(v / T) + 1e-5;
    for (let t = 0; t < T; t++) S[m * T + t] = (S[m * T + t] - a) / v;
  }
}

/* ---------- quem fala e onde há duas vozes ---------- */
const PERM = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
const CLASSES = [[], [0], [1], [2], [0, 1], [0, 2], [1, 2]];
async function vozes(ort, s, x, k, aviso) {
  const W = 10 * SR, H = SR, n = Math.max(1, Math.ceil((x.length - W) / H) + 1), Q = Math.ceil(((n - 1) * H + W) / 270) + 4;
  const V = [0, 1, 2].map(() => new Float64Array(Q)), O = new Float64Array(Q), C = new Float64Array(Q);
  for (let j = 0; j < n; j++) {
    const q = new Float32Array(W); q.set(x.subarray(j * H, Math.min(x.length, j * H + W)));
    const r = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', q, [1, 1, W]) }), y = r[s.outputNames[0]], F = y.dims[1], d = y.data;
    const a = [0, 1, 2].map(() => new Float64Array(F)), o = new Float64Array(F), z = Math.round(j * H / 270);
    for (let f = 0; f < F; f++) for (let c = 1; c < 7; c++) { const p = Math.exp(d[f * 7 + c]); for (const v of CLASSES[c]) a[v][f] += p; if (c > 3) o[f] += p; }
    let melhor = PERM[0], nota = -1;
    for (const p of PERM) { let t = 0; for (let f = 0; f < F; f++) if (C[z + f]) for (let v = 0; v < 3; v++) t += a[p[v]][f] * V[v][z + f] / C[z + f]; if (t > nota) { nota = t; melhor = p; } }
    for (let f = 0; f < F; f++) { for (let v = 0; v < 3; v++) V[v][z + f] += a[melhor[v]][f]; O[z + f] += o[f]; C[z + f]++; }
    aviso((j + 1) / n);
  }
  const m = Math.floor(x.length / 270); for (let f = 0; f < m; f++) { const c = C[f] || 1; for (const v of V) v[f] /= c; O[f] /= c; }
  const tot = v => { let t = 0; for (let f = 0; f < m; f++) t += v[f] > .5; return t; };
  return { V: V.map(v => v.subarray(0, m)).sort((a, b) => tot(b) - tot(a)).slice(0, k), O: O.subarray(0, m) };
}
function trechos(v, lim) {
  const r = []; let a = -1;
  for (let f = 0; f <= v.length; f++) { const on = f < v.length && v[f] > lim; if (on && a < 0) a = f; if (!on && a >= 0) { r.push([a * PASSO + .03, f * PASSO + .03]); a = -1; } }
  return r;
}

/* ---------- leitura das palavras, com a hora de cada uma ---------- */
async function notas(ort, s, x, a, b) {
  const y = x.subarray(Math.max(0, Math.round(a * SR)), Math.min(x.length, Math.round(b * SR))), f = fbank(y); normalizar(f);
  const r = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', f.S, [1, 80, f.T]), [s.inputNames[1]]: new ort.Tensor('int64', BigInt64Array.of(BigInt(f.T)), [1]) });
  const L = r[s.outputNames[0]], [, T, K] = L.dims; return { T, K, d: L.data, passo: y.length / SR / T };
}
async function ler(ort, s, voc, x, a, b) {
  const { T, K, d, passo } = await notas(ort, s, x, a, b), vazio = K - 1, P = []; let ant = -1;
  for (let t = 0; t < T; t++) {
    let m = 0; for (let k = 1; k < K; k++) if (d[t * K + k] > d[t * K + m]) m = k;
    let z = 0; for (let k = 0; k < K; k++) z += Math.exp(d[t * K + k] - d[t * K + m]);
    if (m !== ant && m !== vazio) {
      let p = voc[m]; const h = a + t * passo;
      if (/^[.,?!]$/.test(p)) { if (P.length) { P[P.length - 1].fim = true; P[P.length - 1].pt = p; } }
      else if (p !== '<unk>') { if (p[0] === '▁' || !P.length) { P.push({ t: '', a: h, c: 1 }); p = p.replace('▁', ''); } const w = P[P.length - 1]; w.t += p; w.z = h; w.c = Math.min(w.c, 1 / z); }
    }
    ant = m;
  }
  // maiúscula no meio da frase: possível nome próprio
  return P.filter(p => p.t).map((p, i, A) => ({ ...p, t: p.t.toLowerCase(), nome: i > 0 && /^\p{Lu}\p{L}/u.test(p.t) && !/[.?!]/.test(A[i - 1].pt || '') }));
}

// o texto já é conhecido: acha a hora de cada palavra dele no som (alinhamento forçado). palavras em minúsculas, a e b em segundos
export async function alinhar(ort, s, voc, x, palavras, a, b) {
  alinhar.tok ??= new Map(voc.map((v, i) => [v, i])); const tok = alinhar.tok, C = [], de = [];
  palavras.forEach((p, n) => { let t = '▁' + p; while (t) { let k = Math.min(8, t.length); while (k && !tok.has(t.slice(0, k))) k--; if (!k) { t = t.slice(1); continue; } C.push(tok.get(t.slice(0, k))); de.push(n); t = t.slice(k); } });
  const A = Math.max(0, a - .3), Z = Math.min(x.length / SR, b + .15); if (!C.length || Z - A < .2) return null;
  const { T, K, d, passo } = await notas(ort, s, x, A, Z), S = [K - 1]; for (const c of C) S.push(c, K - 1); if (C.length > T) return null;
  let D = new Float64Array(S.length).fill(-1e18); D[0] = d[K - 1]; D[1] = d[S[1]]; const V = [];
  for (let t = 1; t < T; t++) { const E = new Float64Array(S.length), v = new Uint8Array(S.length);
    for (let j = 0; j < S.length; j++) { let m = D[j], q = 0; if (j && D[j - 1] > m) { m = D[j - 1]; q = 1; } if (j > 1 && j % 2 && S[j] !== S[j - 2] && D[j - 2] > m) { m = D[j - 2]; q = 2; } E[j] = m + d[t * K + S[j]]; v[j] = q; } D = E; V.push(v); }
  let j = D[S.length - 1] > D[S.length - 2] ? S.length - 1 : S.length - 2; if (D[j] < -1e17) return null; const ini = [], fim = [];
  for (let t = T - 1; t >= 0; t--) { if (j % 2) { const n = de[j >> 1]; ini[n] = t; fim[n] ??= t; } if (t) j -= V[t - 1][j]; }
  return palavras.map((_, n) => ini[n] == null ? null : [A + ini[n] * passo + .1, A + (fim[n] + 1) * passo + .1]); // aqui o leitor adianta uns 0,1 s
}

// palavras do contexto escrito pela pessoa: quanto cada uma combina com o SOM no lugar da palavra duvidosa. Só vira sugestão.
export async function contextua(ort, s, voc, x, { p, i, n, a, b }, cands) {
  contextua.tok ??= new Map(voc.map((v, i) => [v, i])); const tok = contextua.tok, cod = P => { const C = []; for (const w of P) { let t = '▁' + w; while (t) { let k = Math.min(8, t.length); while (k && !tok.has(t.slice(0, k))) k--; if (!k) { t = t.slice(1); continue; } C.push(tok.get(t.slice(0, k))); t = t.slice(k); } } return C; };
  const { T, K, d } = await notas(ort, s, x, Math.max(0, a - .3), Math.min(x.length / SR, b + .3)), soma = (u, v) => u === -Infinity ? v : v === -Infinity ? u : Math.max(u, v) + Math.log1p(Math.exp(-Math.abs(u - v)));
  const nota = P => { const S = [K - 1]; for (const c of cod(P)) S.push(c, K - 1); let D = new Float64Array(S.length).fill(-Infinity); D[0] = d[K - 1]; if (S.length > 1) D[1] = d[S[1]];
    for (let t = 1; t < T; t++) { const E = new Float64Array(S.length); for (let j = 0; j < S.length; j++) { let m = D[j]; if (j) m = soma(m, D[j - 1]); if (j > 1 && j % 2 && S[j] !== S[j - 2]) m = soma(m, D[j - 2]); E[j] = m + d[t * K + S[j]]; } D = E; } return soma(D[S.length - 1], D[S.length - 2] ?? -Infinity); };
  const base = nota(p), R = []; for (let k = i; k < i + n; k++) for (const u of [1, 2]) if (k + u <= i + n) for (const c of cands) { const de = p.slice(k, k + u).join(' '); if (de !== c) R.push({ k, u, c, de, d: nota([...p.slice(0, k), c, ...p.slice(k + u)]) - base }); } return R.sort((u, v) => v.d - u.d).slice(0, 12);
}

export async function primeiraLeitura(ort, sv, sf, voc, { x, silencios, limpo, k }, aviso) {
  const { V, O } = await vozes(ort, sv, x, k, p => aviso('vozes', p));
  // trechos de cada voz, cortados nos silêncios medidos e encostados no som
  let S = [];
  V.forEach((v, j) => {
    const g = []; for (const [a, b] of trechos(v, .5)) { const u = g[g.length - 1]; if (u && a - u[1] < .2) u[1] = b; else g.push([a, b]); }
    for (let [a, b] of g) {
      if (limpo) for (const [c, d] of silencios) {
        if (c <= a + .03 && d > a && d - a < .4) a = d;
        else if (c < b && d >= b - .03 && b - c < .4) { b = c; }
        else if (c > a && d < b && d - c >= .2) { if (c - a > .08) S.push({ v: j, a, b: c }); a = d; }
      }
      if (b - a > .1) S.push({ v: j, a, b });
    }
  });
  S.sort((p, q) => p.a - q.a);
  // sobreposições: entre dois falantes reconhecidos, ou só um sinal de segunda voz
  const sobre = [];
  S.forEach((p, i) => { for (const q of S.slice(i + 1)) { const a = Math.max(p.a, q.a), b = Math.min(p.b, q.b); if (p.v !== q.v && b - a >= .08) { sobre.push({ a, b, p: p.a, q: q.a, firme: b - a >= .2 }); if (q.b <= p.b + .1) q.dentro = true; } } });
  for (const [a, b] of trechos(O, .3)) if (b - a >= .1 && !sobre.some(s => s.a < b && s.b > a)) sobre.push({ a, b, firme: false });
  // turnos: mesma voz sem outra no meio; quem fica todo por baixo de outra voz vira só pergunta
  const turnos = [];
  for (const s of S) { if (s.dentro) continue; const u = turnos[turnos.length - 1], f = u && u.segs[u.segs.length - 1]; if (u && u.v === s.v && s.a - f.b < 3 && s.b - u.segs[0].a < 20) u.segs.push(s); else turnos.push({ v: s.v, segs: [s] }); }
  for (let i = 0; i < turnos.length; i++) {
    const t = turnos[i].segs, A = t[0].a, B = t[t.length - 1].b;
    const P = await ler(ort, sf, voc, x, A - .15, B + .15);
    // o leitor adianta as palavras uns 0,2 s; a primeira fica no início do som
    P.forEach((p, n) => p.a = n ? p.a + .2 : A); t.forEach(s => s.pal = []);
    // segunda leitura, com mais som em volta; onde as duas discordam, a palavra fica como dúvida
    const outra = new Set((await ler(ort, sf, voc, x, Math.max(0, A - 4), Math.min(x.length / SR, B + 4))).map(p => p.t));
    for (const p of P) if (!outra.has(p.t) && p.c < .9) p.c = Math.min(p.c, .4);
    let j = 0; for (const p of P) { while (j < t.length - 1 && p.a > (t[j].b + t[j + 1].a) / 2 - .04) j++; t[j].pal.push(p); }
    aviso('fala', (i + 1) / turnos.length);
  }
  return { turnos: turnos.map(t => ({ v: t.v, segs: t.segs.filter(s => s.pal.length || s.b - s.a > .25).map(({ a, b, pal }) => ({ a, b, pal })) })).filter(t => t.segs.length), sobre: sobre.sort((a, b) => a.a - b.a) };
}

/* ---------- baixar os modelos uma vez e guardar no navegador ---------- */
const PARTES = 6, TAM = 131279704;
const banco = () => new Promise((ok, no) => { const r = indexedDB.open('transcricao-ac-modelos', 1); r.onupgradeneeded = () => r.result.createObjectStore('m'); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
const pedir = r => new Promise((ok, no) => { r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
async function arquivo(nome, somar) {
  let db = null; try { db = await banco(); const g = await pedir(db.transaction('m').objectStore('m').get(nome)); if (g) { somar(g.byteLength); return new Uint8Array(g); } } catch { }
  const r = await fetch(new URL(nome, import.meta.url)); if (!r.ok) throw new Error('baixar ' + nome + ' (' + r.status + ')');
  const L = r.body.getReader(), pd = []; let n = 0; for (;;) { const { done, value } = await L.read(); if (done) break; pd.push(value); n += value.length; somar(value.length); }
  const u = new Uint8Array(n); let o = 0; for (const p of pd) { u.set(p, o); o += p.length; }
  try { if (db) await pedir(db.transaction('m', 'readwrite').objectStore('m').put(u.buffer.slice(0), nome)); } catch { }
  return u;
}
let pronto = null;
async function preparar(aviso) {
  const total = TAM + 5992913 + 14848852; let n = 0; const somar = q => { n += q; aviso('baixar', Math.min(1, n / total)); };
  const ort = await import('./ort.wasm.bundle.min.mjs');
  ort.env.wasm.wasmBinary = await arquivo('motor.wasm', somar); ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const vz = await arquivo('vozes.bin', somar), M = new Uint8Array(TAM); let o = 0;
  for (let i = 1; i <= PARTES; i++) { const p = await arquivo(`fala-${i}.bin`, somar); M.set(p, o); o += p.length; }
  if (o !== TAM) throw new Error('o leitor chegou incompleto');
  aviso('montar', 0);
  const voc = []; for (const l of (await (await fetch(new URL('vocabulario.txt', import.meta.url))).text()).split('\n')) { const i = l.lastIndexOf(' '); if (i > 0) voc[+l.slice(i + 1)] = l.slice(0, i); }
  return { ort, voc, sv: await ort.InferenceSession.create(vz), sf: await ort.InferenceSession.create(M) };
}
let fila = Promise.resolve(); // um pedido de cada vez
async function atende(e) {
  const aviso = (etapa, p) => postMessage({ etapa, p }), { alinha, contexto, x, vez } = e.data;
  try {
    pronto ??= preparar(aviso); const m = await pronto, R = [];
    if (alinha) { for (const l of alinha) { R.push({ id: l.id, k: l.k, w: await alinhar(m.ort, m.sf, m.voc, x, l.p, l.a, l.b) }); aviso('sinc', R.length / alinha.length); } return postMessage({ alinhado: R, vez }); }
    if (contexto) { for (const q of contexto.q) { R.push({ id: q.id, s: await contextua(m.ort, m.sf, m.voc, x, q, contexto.c) }); aviso('ctx', R.length / contexto.q.length); } return postMessage({ sugestoes: R, vez }); }
    postMessage({ fim: await primeiraLeitura(m.ort, m.sv, m.sf, m.voc, e.data, aviso) });
  } catch (err) { pronto = null; postMessage({ erro: String(err && err.message || err) }); }
}
if (typeof self !== 'undefined' && typeof WorkerGlobalScope !== 'undefined') self.onmessage = e => { fila = fila.then(() => atende(e)); };
