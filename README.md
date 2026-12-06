# nethra-turn

Turn detector for Nethra, Karthik's call assistant. Google Voice loads `index.html` in a hidden, sandboxed frame,
streams the other caller's audio to it, and gets back two events: `start` (they began talking) and
`end` (they finished their sentence). That lets Nethra answer quickly without cutting people off mid-thought.

- Speech on/off: [Silero VAD](https://github.com/snakers4/silero-vad) v6.2.3 (MIT)
- Sentence finished?: [Pipecat Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) (BSD-2-Clause), pinned HF revision
- Runtime: [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.17.3 (MIT), SRI-checked
- `stfeat.js`: Whisper-style log-mel features in plain JS, matching Pipecat's reference to 1e-6
- `turn.js`: the pause/decide logic, following Pipecat's `base_smart_turn.py`

Free, static, no server, no data stored.
