# anima — circlestone-labs Anima: anime/illustration text-to-image (Cosmos-Predict2 2B DiT + LLMAdapter, ComfyUI single-file)

Text to image and variation (SDEdit renoise at `strength`); no instruction edits. A converted single-file
ComfyUI checkpoint (`scripts/convert_anima_weights.py`): three root shards plus a Qwen BPE and a T5 tokenizer
dir. Rectified flow on a CONST schedule, f32 end to end.

## Files

| File | Owns |
|---|---|
| `config.zig` | MLX-free: claims (`anima`, marker `transformer.safetensors`), caps (1920 max, the pack's `recommended_cfg`, variation gated on the VAE encoder), bills (f32-resident load, per-canvas request) |
| `plugin.zig` | the media table: the job (body via `sdk/media/image_request`, the pack's steps/CFG fallback), variation wiring, LoRA, PNG |
| `anima.zig` | the engine: DiT + adapter + TE + VAE loads, both tokenizers, schedule, sampling and CFG, LoRA attach |
| `t5_tokenizer.zig` | the T5 SentencePiece unigram (Viterbi) tokenizer for the adapter's `t5xxl_ids` |

## Rules

- `ModelType.FLOW`, not `COSMOS_RFLOW`, despite the Cosmos DiT name: comfy's `Anima.__init__` never passes
  `FLOW_COSMOS`. `calculate_denoised = x − v·sigma`, CFG combines on the raw velocity (`cfgCombine`), the sigma
  grid is `time_snr_shift(3.0, i/1000)` (`buildSimpleSchedule`).
- 1920 max side (`config.max_dim`): comfy caps every cosmos_predict2/anima checkpoint at 240 latent pixels, and
  ×8 (the VAE's downsample) is what the DiT's RoPE NTK extrapolation was calibrated against. Past it nothing
  crashes — only unverified quality.
- The pack names its own recipe: `recommended_cfg` is `caps.default_guidance` and `recommended_steps` the step
  fallback. cfg 1.0 (Turbo) skips the uncond forward entirely; only `guidance_scale != 1.0` pays the second.
- An empty prompt must still encode: the raw Qwen BPE emits zero tokens for `""`, and a `[1,0,1024]` hidden
  state binds a 0-byte Metal buffer that segfaults RMSNorm. `encodePrompt` substitutes the Qwen EOS (151643; the
  pack's vocab.json+merges.txt tokenizer leaves `eos_id` null) — the default CFG uncond branch hits this.
- f32 end to end: every weight is upcast at load whatever its on-disk dtype, so `bill_load` bills element counts at
  4 bytes (a bf16 pack at twice its file bytes) plus a default canvas's transient, and `bill_request` prices a bigger
  canvas over it. bf16 is unverified — do not "optimize" to it.
- The geometry comes from the PACK (the DiT from config.json's optional `dit`, the adapter's and TE's layer counts and
  head dims from the weight shapes) so the conformance fixture can be tiny; absent keys keep the 2B defaults, so a
  real checkpoint loads at the same shape it always did.
- LoRA arch `generic`: no alias table — the file's keys match the checkpoint's own module path
  (`blocks.N.self_attn.q_proj`) verbatim, with the shared wrapper prefixes (`diffusion_model.`) stripped; zero
  matches is refused by name, never a silent no-op.
- No edit path: `mode:"edit"` is refused, and variation needs the VAE's encoder — `caps.img2img` peeks the VAE
  shard's header for `encoder.conv1`, so a pack without it declines variation by name.

## Proofs

- Conformance fixture (`conformanceFixture`): the suite checks claims/caps/bills without MLX and, on a real
  GPU, loads + steps + encodes the tiny pack.
- Env-gated reference oracles (`zig build test -Dtest-filter=anima`, fixtures via `tests/dump_anima_*_fixtures.py`):
  `ANIMA_DIT` + `ANIMA_ADAPTER_FIXTURE` / `ANIMA_DIT_FIXTURE`, `ANIMA_VAE` + `ANIMA_VAE_FIXTURE` /
  `ANIMA_VAE_ENC_FIXTURE`, `ANIMA_TE` + `ANIMA_TE_FIXTURE`, `ANIMA_T5_TOKENIZER` + `ANIMA_T5_FIXTURE`, `ANIMA_MODEL_DIR`.
- Live: `ANIMA_MODEL=<dir> ./tests/test_anima_gen.sh` (PNG size, pack-recipe fallback, CFG engagement, the
  SDEdit gradient, the named refusals) and the `anima` row of `tests/test_multi_lora.sh`.

## Known issues

- No quantization (the converter's own doc: "DELIBERATELY NOT DONE HERE"); f32 only — bf16 unverified.
- No per-step previews; the VAE-encode oracle has no torch-generated fixture yet, so the encoder is checked
  behaviorally by the script's SDEdit arms.
- No CI coverage of a real pack: every oracle and the live script are env-gated on a converted checkpoint.
