// Smart Turn v3 log-mel features in plain JS (no dependencies).
// Mirrors pipecat/audio/turn/smart_turn/_whisper_features.py:
// 8 s @16 kHz, zero-mean/unit-var waveform norm, periodic Hann, n_fft 400, hop 160,
// reflect-padded centered STFT, Slaney mel (80 bins, 0-8 kHz), log10, drop last frame,
// clamp to max-8, (x+4)/4. Output Float32Array(80*800), row-major [mel][frame].
const ST = (() => {
  const SR = 16000, N_FFT = 400, HOP = 160, N_MELS = 80, N_SAMPLES = SR * 8, N_BINS = N_FFT / 2 + 1, N_FRAMES = 800;
  const hzToMel = (f) => f < 1000 ? 3 * f / 200 : 15 + Math.log(f / 1000) * (27 / Math.log(6.4));
  const melToHz = (m) => m < 15 ? 200 * m / 3 : 1000 * Math.exp((Math.log(6.4) / 27) * (m - 15));
  // Mel filterbank, stored [mel][bin]
  const MEL = (() => {
    const mMin = hzToMel(0), mMax = hzToMel(SR / 2), ff = new Float64Array(N_MELS + 2);
    for (let i = 0; i < N_MELS + 2; i++) ff[i] = melToHz(mMin + (mMax - mMin) * i / (N_MELS + 1));
    const out = new Float64Array(N_MELS * N_BINS);
    for (let m = 0; m < N_MELS; m++) {
      const enorm = 2 / (ff[m + 2] - ff[m]);
      for (let k = 0; k < N_BINS; k++) {
        const f = (SR / 2) * k / (N_BINS - 1);
        const down = (f - ff[m]) / (ff[m + 1] - ff[m]);
        const up = (ff[m + 2] - f) / (ff[m + 2] - ff[m + 1]);
        out[m * N_BINS + k] = Math.max(0, Math.min(down, up)) * enorm;
      }
    }
    return out;
  })();
  const WIN = new Float64Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) WIN[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N_FFT);
  // Mixed-radix FFT for N = 400 = 2*2*2*2*5*5 (exact DFT, about 10x faster than naive).
  const FACT = [2, 2, 2, 2, 5, 5];
  const TWC = new Float64Array(N_FFT), TWS = new Float64Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) { TWC[i] = Math.cos(-2 * Math.PI * i / N_FFT); TWS[i] = Math.sin(-2 * Math.PI * i / N_FFT); }
  // in-place recursive DIT on (re, im) with stride; writes to (ore, oim) at offset
  function fft(re, im, off, stride, n, fi, ore, oim, ooff) {
    if (n === 1) { ore[ooff] = re[off]; oim[ooff] = im[off]; return; }
    const p = FACT[fi], m = n / p;
    for (let q = 0; q < p; q++) fft(re, im, off + q * stride, stride * p, m, fi + 1, ore, oim, ooff + q * m);
    const tr = new Float64Array(p), ti = new Float64Array(p), step = N_FFT / n;
    for (let k = 0; k < m; k++) {
      for (let q = 0; q < p; q++) { const idx = ooff + q * m + k, w = (q * k * step) % N_FFT, a = ore[idx], b = oim[idx]; tr[q] = a * TWC[w] - b * TWS[w]; ti[q] = a * TWS[w] + b * TWC[w]; }
      for (let r = 0; r < p; r++) { let sr = 0, si = 0; for (let q = 0; q < p; q++) { const w = ((q * r) % p) * (N_FFT / p); sr += tr[q] * TWC[w] - ti[q] * TWS[w]; si += tr[q] * TWS[w] + ti[q] * TWC[w]; } ore[ooff + k + r * m] = sr; oim[ooff + k + r * m] = si; }
    }
  }
  const FR = new Float64Array(N_FFT), FI = new Float64Array(N_FFT), OR = new Float64Array(N_FFT), OI = new Float64Array(N_FFT);

  // audio: Float32Array at 16 kHz (any length). Keeps the LAST 8 s, left-pads with zeros (pipecat truncate_audio_to_last_n_seconds).
  function features(audio) {
    const x = new Float32Array(N_SAMPLES);
    if (audio.length >= N_SAMPLES) x.set(audio.subarray(audio.length - N_SAMPLES)); else x.set(audio, N_SAMPLES - audio.length);
    let mean = 0; for (let i = 0; i < N_SAMPLES; i++) mean += x[i]; mean /= N_SAMPLES;
    let v = 0; for (let i = 0; i < N_SAMPLES; i++) { const d = x[i] - mean; v += d * d; } v /= N_SAMPLES;
    const sd = Math.sqrt(v + 1e-7);
    const pad = N_FFT / 2, L = N_SAMPLES + 2 * pad, p = new Float64Array(L);
    for (let i = 0; i < N_SAMPLES; i++) p[pad + i] = Math.fround((x[i] - mean) / sd);
    for (let i = 0; i < pad; i++) { p[pad - 1 - i] = p[pad + 1 + i]; p[pad + N_SAMPLES + i] = p[pad + N_SAMPLES - 2 - i]; }
    const nFramesAll = 1 + Math.floor((L - N_FFT) / HOP); // 801
    const logs = new Float64Array(N_MELS * N_FRAMES); let mx = -Infinity;
    const fr = new Float64Array(N_FFT), pw = new Float64Array(N_BINS);
    for (let t = 0; t < N_FRAMES; t++) { // last frame (800) dropped
      const o = t * HOP;
      for (let n = 0; n < N_FFT; n++) fr[n] = p[o + n] * WIN[n];
      FR.set(fr); FI.fill(0); fft(FR, FI, 0, 1, N_FFT, 0, OR, OI, 0);
      for (let k = 0; k < N_BINS; k++) pw[k] = OR[k] * OR[k] + OI[k] * OI[k];
      for (let m = 0; m < N_MELS; m++) { let s = 0; const b = m * N_BINS; for (let k = 0; k < N_BINS; k++) s += MEL[b + k] * pw[k]; const l = Math.log10(Math.max(1e-10, s)); logs[m * N_FRAMES + t] = l; if (l > mx) mx = l; }
    }
    void nFramesAll;
    const out = new Float32Array(N_MELS * N_FRAMES);
    for (let i = 0; i < out.length; i++) out[i] = (Math.max(logs[i], mx - 8) + 4) / 4;
    return out;
  }
  return { features, SR };
})();
if (typeof module !== 'undefined') module.exports = ST;
