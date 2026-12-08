// Nethra turn detector: Silero VAD (speech on/off) + Pipecat Smart Turn v3 (is the sentence finished?).
// Runs inside its own sandboxed page. Feed 16 kHz Float32 audio with push(); events come out via onEvent.
// Logic follows pipecat's base_smart_turn.py: VAD stop -> ask Smart Turn -> end turn if complete,
// otherwise keep waiting until the hard silence timeout.
class NethraTurn {
  constructor(opts = {}) {
    this.o = Object.assign({
      vadConf: 0.5,        // Silero speech probability threshold
      startMs: 96,         // speech needed before we call it a turn start
      earlyMs: 96,         // pause after which Smart Turn starts thinking (runs while we wait)
      stopMs: 160,         // minimum pause before a turn can end
      hardStopMs: 1200,    // pause after which the turn ends no matter what
      shortMs: 1200,       // utterances with less speech than this ("Hello?") use shortThreshold
      shortThreshold: 0.3,
      recheckMs: 256,      // second look if the early one said "not finished"
      preMs: 500,          // audio kept from before speech start
      turnThreshold: 0.5,  // Smart Turn: P(complete) above this ends the turn
    }, opts);
    this.onEvent = () => {};
    this.buf = new Float32Array(0);
    this.ctx = new Float32Array(64);
    this.state = new Float32Array(2 * 1 * 128);
    this.speaking = false; this.speechRun = 0; this.silence = 0; this.asked = false; this.quietSinceReset = 0; this.pendingP = null; this.voicedMs = 0;
    this.pre = []; this.seg = []; this.busy = Promise.resolve();
  }
  // src = { vadUrl, vadSha256, stUrl, stSha256 }: model files are checked against pinned SHA-256 hashes before use.
  async init(ort, src) {
    const get = async (url, sha) => {
      const buf = await (await fetch(url)).arrayBuffer();
      const h = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buf))).map(b => b.toString(16).padStart(2, '0')).join('');
      if (sha && h !== sha) throw new Error('hash mismatch for ' + url);
      return buf;
    };
    const [vad, st] = await Promise.all([get(src.vadUrl, src.vadSha256), get(src.stUrl, src.stSha256)]);
    this.ort = ort;
    this.vad = await ort.InferenceSession.create(vad, (this.eps||{}));
    this.st = await ort.InferenceSession.create(st, (this.eps||{}));
    // warm up Smart Turn once so the first real turn isn't slow
    await this.st.run({ input_features: new ort.Tensor('float32', ST.features(new Float32Array(16000)), [1, 80, 800]) });
  }
  push(f32) {
    const b = new Float32Array(this.buf.length + f32.length); b.set(this.buf); b.set(f32, this.buf.length); this.buf = b;
    while (this.buf.length >= 512) {
      const chunk = this.buf.slice(0, 512); this.buf = this.buf.slice(512);
      this.busy = this.busy.then(() => this._chunk(chunk)).catch(e => this.onEvent({ type: 'error', msg: String(e && e.message || e) }));
    }
  }
  async _vad(chunk) {
    const ort = this.ort, x = new Float32Array(576); x.set(this.ctx); x.set(chunk, 64);
    const r = await this.vad.run({ input: new ort.Tensor('float32', x, [1, 576]), state: new ort.Tensor('float32', this.state, [2, 1, 128]), sr: new ort.Tensor('int64', BigInt64Array.from([16000n]), []) });
    const outs = this.vad.outputNames; this.state = r[outs[1]].data.slice(); this.ctx = x.slice(512);
    return r[outs[0]].data[0];
  }
  async _chunk(chunk) {
    const ms = 32, p = await this._vad(chunk), o = this.o, voiced = p >= o.vadConf;
    if (!this.speaking) {
      this.pre.push(chunk); if (this.pre.length * ms > o.preMs) this.pre.shift();
      this.speechRun = voiced ? this.speechRun + 1 : 0;
      this.quietSinceReset = voiced ? 0 : this.quietSinceReset + 1;
      if (this.quietSinceReset * ms > 5000) { this.state = new Float32Array(256); this.ctx = new Float32Array(64); this.quietSinceReset = 0; }
      if (this.speechRun * ms >= o.startMs) {
        this.speaking = true; this.seg = this.pre.slice(); this.pre = []; this.silence = 0; this.asked = false; this.pendingP = null; this.heldOnce = false; this.voicedMs = this.speechRun * ms;
        this.onEvent({ type: 'start', t: Date.now() });
      }
      return;
    }
    this.seg.push(chunk);
    if (this.seg.length * ms > 8000) this.seg.shift();
    if (voiced) { this.silence = 0; this.asked = false; this.pendingP = null; this.heldOnce = false; this.voicedMs += ms; return; }
    this.silence++;
    const silMs = this.silence * ms;
    // ask early (fast path); if the answer was "not finished", ask once more at a normal pause length
    const again = this.asked === 1 && silMs >= o.recheckMs && this.pendingP != null && this.pendingP <= (this.voicedMs < o.shortMs ? o.shortThreshold : o.turnThreshold);
    if ((silMs >= o.earlyMs && !this.asked) || again) {
      this.asked = (this.asked || 0) + 1;
      const all = new Float32Array(this.seg.length * 512); this.seg.forEach((c, i) => all.set(c, i * 512));
      const t0 = Date.now();
      const r = await this.st.run({ input_features: new this.ort.Tensor('float32', ST.features(all), [1, 80, 800]) });
      this.pendingP = r[this.st.outputNames[0]].data[0]; this.infMs = Date.now() - t0;
    }
    if (this.pendingP != null && silMs >= o.stopMs) {
      const thr = this.voicedMs < o.shortMs ? o.shortThreshold : o.turnThreshold;
      if (this.pendingP > thr) return this._end('model', this.pendingP, silMs, this.infMs);
      if (!this.heldOnce) { this.heldOnce = true; this.onEvent({ type: 'hold', p: this.pendingP, silenceMs: silMs, infMs: this.infMs }); }
    }
    if (silMs >= o.hardStopMs) this._end('timeout', this.pendingP, silMs, 0);
  }
  _end(reason, p, silenceMs, infMs) {
    const voicedMs = this.voicedMs;
    this.speaking = false; this.speechRun = 0; this.silence = 0; this.asked = false; this.seg = []; this.pre = []; this.pendingP = null; this.heldOnce = false; this.voicedMs = 0;
    this.onEvent({ type: 'end', reason, p, silenceMs, infMs, voicedMs, t: Date.now() });
  }
}
if (typeof module !== 'undefined') module.exports = NethraTurn;
