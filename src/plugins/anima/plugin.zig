//! Anima (circlestone-labs: an NVIDIA Cosmos-Predict2 2B DiT with its `LLMAdapter`, a Qwen3-0.6B text encoder and the
//! Qwen-Image VAE) on the media table: text to image and variation (SDEdit renoise at `strength`). A job is one
//! prompt; the result is a PNG.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const job = @import("../../sdk/media/job.zig");
const image_request = @import("../../sdk/media/image_request.zig");
const image_pixels = @import("../../sdk/media/image_pixels.zig");
const log = @import("../../sdk/util/log.zig");
const LoraSet = @import("../../sdk/media/lora_set.zig").LoraSet;
const lora_mod = @import("../../sdk/weights/lora.zig");
const mlx = @import("../../mlx/ffi.zig");
const anima = @import("anima.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = abi.Str.of(config.required_file),
    .modality = .image,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &config.billRequest,
    .load = &load,
    .unload = &unload,
    .set_loras = &setLoras,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

/// The variation source an anima job takes: itself, no in-context references.
const ref_cap = 1;

const Engine = struct {
    a: *anima.Engine,
    loras: LoraSet = .{},
    png: []u8 = &.{},

    /// The DiT as `LoraSet` drives it.
    fn dit(e: *Engine) Dit {
        return .{ .d = &e.a.dit };
    }
};

const Dit = struct {
    d: *anima.Dit,
    pub fn attachLora(self: Dit, stack: *const lora_mod.Stack) u32 {
        return anima.attachLora(self.d, stack);
    }
    pub fn detachLora(self: Dit) void {
        anima.detachLora(self.d);
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const e = gpa.create(Engine) catch {
        out.* = Verdict.refuse(.failed, "anima: out of memory");
        return null;
    };
    const a = anima.Engine.loadOn(io, gpa, ctx.model_dir.slice(), .{ .ctx = ctx.stream.ctx }) catch |err| {
        gpa.destroy(e);
        out.* = job.failure(err, "anima: the pack does not load");
        return null;
    };
    e.* = .{ .a = a };
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    e.loras.clear(e.dit());
    e.a.deinit();
    gpa.free(e.png);
    gpa.destroy(e);
}

/// Anima has no community key-spelling convention to build an alias table from, so an adapter's module names match
/// the checkpoint's own verbatim.
fn setLoras(ep: *anyopaque, loras: abi.Span(abi.Lora)) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    return e.loras.set(gpa, loras.slice(), .generic, e.dit());
}

const decode_refusal = Verdict.refuse(.unsupported, "could not decode 'image' (PNG/JPEG supported)");

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    var body = job.Body.parse(gpa, req.body.slice()) orelse return Verdict.refuse(.unsupported, "invalid JSON body");
    defer body.deinit();

    // What the pack itself recommends, so a request that names no steps and no CFG scale gets its variant's recipe.
    var pack_caps: abi.MediaCaps = .{};
    var pack_steps: u32 = 0;
    if (req.dir) |d| {
        config.caps(d, &pack_caps);
        pack_steps = config.recommendedSteps(d);
    }
    const spec: image_request.Spec = .{
        .img2img = e.a.vae.hasEncoder(),
        .guidance = true,
        .default_guidance = if (pack_caps.default_guidance > 0) pack_caps.default_guidance else 1,
        .edit_ref_cap = ref_cap,
    };
    var inputs: [ref_cap][]const u8 = undefined;
    const in = req.inputs.slice();
    if (in.len > inputs.len) return Verdict.named(.unsupported, spec.too_many_refs);
    for (in, 0..) |s, i| inputs[i] = s.slice();
    const j = switch (image_request.parse(.{ .obj = body.parsed.value.object }, inputs[0..in.len], spec)) {
        .ok => |j| j,
        .bad => |v| return v,
    };
    if (j.mode == .edit) return Verdict.refuse(.unsupported, "anima has no instruction editing (no reference conditioning)");

    // A multiple of 16 (the 2x2 patch over the VAE's 8x downsample) inside comfy's 1920 cap.
    var w = image_request.clamp16(j.req_w);
    var h = image_request.clamp16(j.req_h);
    const fit = image_request.fitWithinCap(w, h, config.max_dim);
    w = fit.w;
    h = fit.h;

    const steps: u32 = if (j.steps != 0) j.steps else if (pack_steps != 0) pack_steps else config.default_steps;
    var opts: anima.GenOpts = .{ .negative_prompt = j.negative_prompt };
    var pix: ?mlx.mlx_array = null;
    defer if (pix) |p| {
        _ = mlx.mlx_array_free(p);
    };
    if (j.mode == .variation) {
        pix = image_pixels.decodeVariation(gpa, j.image.?, h, w, j.strength) orelse return decode_refusal;
        opts.init_image = pix;
        opts.start_step = image_request.img2imgStartStep(steps, j.strength);
    }
    log.info("[image] anima: {d}x{d}, {d} steps, cfg {d:.2}{s}\n", .{
        w, h, steps, j.guidance_scale, if (opts.init_image != null) " (variation)" else "",
    });

    const sp = job.progressOf(progress);
    const img = e.a.generateImageOpts(gpa, j.prompt, w, h, j.seed, steps, j.guidance_scale, opts, sp) catch |err|
        return if (err == error.Cancelled) job.client_left else job.failure(err, "generation failed");
    defer _ = mlx.mlx_array_free(img);
    // The image is lazy until here: a Metal failure in the denoise surfaces in the encode.
    const png = image_pixels.toPng(gpa, img, e.a.s) catch |err| return job.failure(err, "generation failed");
    gpa.free(e.png);
    e.png = png;
    return .ok;
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.png.len == 0) return Verdict.refuse(.failed, "anima: no finished job to encode");
    out.* = .of(e.png);
    return .ok;
}

// ── the tiny pack ──

/// The fixture geometry: the real 2B pack's STRUCTURE (the DiT's AdaLN-LoRA triples, the adapter's Perceiver
/// blocks, the VAE's 15-up / 11-down resample pattern) at a fraction of the widths. The DiT's numbers ride
/// config.json's `"dit"` object; the adapter's and the text encoder's are derived from the weight shapes.
const fx_dim = 256; // DiT width; 8 heads x head_dim 32 (rope3d's (h,w) bands need head_dim >= 6)
const fx_heads = 8;
const fx_blocks = 2;
const fx_ctx = 128; // the adapter's width = the DiT's crossattn_emb_channels; 16 adapter heads x 8
const fx_te_hidden = 64;
const fx_te_hd = 16; // 16 TE heads x 16 = 256 q rows; 8 kv heads x 16 = 128 k rows
const fx_vae_c = 8;
const fx_latent = 16;
const fx_adaln_r = 256; // Config.adaln_lora_dim

/// The T5 vocab: `</s>` at 1 and `<unk>` at 2 (the tokenizer's fixed ids), pieces covering "a red cat".
/// Its length is the adapter's embedding-table rows.
const fx_t5_vocab = 17;
const fx_t5_json =
    \\{"model":{"type":"Unigram","vocab":[
    \\["<pad>",0.0],["</s>",0.0],["<unk>",0.0],
    \\["▁",-2.0],["a",-4.0],["r",-4.0],["e",-4.0],["d",-4.0],["c",-4.0],["t",-4.0],
    \\["at",-3.0],["ed",-3.0],["▁a",-100.0],["▁r",-100.0],["▁c",-100.0],["cat",-9.0],["red",-9.0]
    \\]}}
;

fn fxLinear(t: *sdk.tensors.Tensors, comptime fmt: []const u8, args: anytype, out: u64, in: u64, bias: bool) !void {
    try t.rand(fmt ++ ".weight", args, &.{ out, in }, .BF16, 0.4 / @sqrt(@as(f32, @floatFromInt(in))));
    if (bias) try t.rand(fmt ++ ".bias", args, &.{out}, .BF16, 0.02);
}

/// The DiT and the LLMAdapter, as `transformer.safetensors` carries them under the turbo spelling's prefix.
fn buildDit(d: *sdk.tensors.Tensors) !void {
    const hd = fx_dim / fx_heads;
    const p = "model.diffusion_model";
    try d.rand(p ++ ".x_embedder.proj.1.weight", .{}, &.{ fx_dim, 68 }, .BF16, 0.05);
    try fxLinear(d, p ++ ".t_embedder.1.linear_1", .{}, fx_dim, fx_dim, false);
    try fxLinear(d, p ++ ".t_embedder.1.linear_2", .{}, 3 * fx_dim, fx_dim, false);
    try d.fill(p ++ ".t_embedding_norm.weight", .{}, &.{fx_dim}, .BF16, 1);
    try fxLinear(d, p ++ ".final_layer.adaln_modulation.1", .{}, fx_adaln_r, fx_dim, false);
    try fxLinear(d, p ++ ".final_layer.adaln_modulation.2", .{}, 2 * fx_dim, fx_adaln_r, false);
    try fxLinear(d, p ++ ".final_layer.linear", .{}, fx_latent * 4, fx_dim, false);
    for (0..fx_blocks) |i| {
        inline for (.{ "self_attn", "cross_attn", "mlp" }) |part| {
            try fxLinear(d, p ++ ".blocks.{d}.adaln_modulation_" ++ part ++ ".1", .{i}, fx_adaln_r, fx_dim, false);
            try fxLinear(d, p ++ ".blocks.{d}.adaln_modulation_" ++ part ++ ".2", .{i}, 3 * fx_dim, fx_adaln_r, false);
        }
        inline for (.{ "self_attn", "cross_attn" }) |part| {
            const kv_in: u64 = if (std.mem.eql(u8, part, "self_attn")) fx_dim else fx_ctx;
            try fxLinear(d, p ++ ".blocks.{d}." ++ part ++ ".q_proj", .{i}, fx_dim, fx_dim, false);
            try d.fill(p ++ ".blocks.{d}." ++ part ++ ".q_norm.weight", .{i}, &.{hd}, .BF16, 1);
            try fxLinear(d, p ++ ".blocks.{d}." ++ part ++ ".k_proj", .{i}, fx_dim, kv_in, false);
            try d.fill(p ++ ".blocks.{d}." ++ part ++ ".k_norm.weight", .{i}, &.{hd}, .BF16, 1);
            try fxLinear(d, p ++ ".blocks.{d}." ++ part ++ ".v_proj", .{i}, fx_dim, kv_in, false);
            try fxLinear(d, p ++ ".blocks.{d}." ++ part ++ ".output_proj", .{i}, fx_dim, fx_dim, false);
        }
        try fxLinear(d, p ++ ".blocks.{d}.mlp.layer1", .{i}, 4 * fx_dim, fx_dim, false);
        try fxLinear(d, p ++ ".blocks.{d}.mlp.layer2", .{i}, fx_dim, 4 * fx_dim, false);
    }

    const a = p ++ ".llm_adapter";
    const ahd = fx_ctx / 16; // ADAPTER_HEADS
    try d.rand(a ++ ".embed.weight", .{}, &.{ fx_t5_vocab, fx_ctx }, .BF16, 0.05);
    try fxLinear(d, a ++ ".out_proj", .{}, fx_ctx, fx_ctx, true);
    try d.fill(a ++ ".norm.weight", .{}, &.{fx_ctx}, .BF16, 1);
    inline for (.{ "self_attn", "cross_attn" }) |part| {
        const kv_in: u64 = if (std.mem.eql(u8, part, "self_attn")) fx_ctx else fx_te_hidden;
        try d.fill(a ++ ".blocks.0.norm_" ++ part ++ ".weight", .{}, &.{fx_ctx}, .BF16, 1);
        try fxLinear(d, a ++ ".blocks.0." ++ part ++ ".q_proj", .{}, fx_ctx, fx_ctx, false);
        try d.fill(a ++ ".blocks.0." ++ part ++ ".q_norm.weight", .{}, &.{ahd}, .BF16, 1);
        try fxLinear(d, a ++ ".blocks.0." ++ part ++ ".k_proj", .{}, fx_ctx, kv_in, false);
        try d.fill(a ++ ".blocks.0." ++ part ++ ".k_norm.weight", .{}, &.{ahd}, .BF16, 1);
        try fxLinear(d, a ++ ".blocks.0." ++ part ++ ".v_proj", .{}, fx_ctx, kv_in, false);
        try fxLinear(d, a ++ ".blocks.0." ++ part ++ ".o_proj", .{}, fx_ctx, fx_ctx, false);
    }
    try d.fill(a ++ ".blocks.0.norm_mlp.weight", .{}, &.{fx_ctx}, .BF16, 1);
    try fxLinear(d, a ++ ".blocks.0.mlp.0", .{}, 4 * fx_ctx, fx_ctx, true);
    try fxLinear(d, a ++ ".blocks.0.mlp.2", .{}, fx_ctx, 4 * fx_ctx, true);
}

fn buildTe(t: *sdk.tensors.Tensors) !void {
    const q: u64 = 16 * fx_te_hd; // TE_HEADS (16) x head_dim
    const kv: u64 = 8 * fx_te_hd; // 8 kv heads
    try t.rand("model.embed_tokens.weight", .{}, &.{ 256, fx_te_hidden }, .BF16, 0.05);
    try t.fill("model.norm.weight", .{}, &.{fx_te_hidden}, .BF16, 1);
    for (0..2) |i| {
        try t.fill("model.layers.{d}.input_layernorm.weight", .{i}, &.{fx_te_hidden}, .BF16, 1);
        try t.fill("model.layers.{d}.post_attention_layernorm.weight", .{i}, &.{fx_te_hidden}, .BF16, 1);
        try fxLinear(t, "model.layers.{d}.self_attn.q_proj", .{i}, q, fx_te_hidden, false);
        try t.fill("model.layers.{d}.self_attn.q_norm.weight", .{i}, &.{fx_te_hd}, .BF16, 1);
        try fxLinear(t, "model.layers.{d}.self_attn.k_proj", .{i}, kv, fx_te_hidden, false);
        try t.fill("model.layers.{d}.self_attn.k_norm.weight", .{i}, &.{fx_te_hd}, .BF16, 1);
        try fxLinear(t, "model.layers.{d}.self_attn.v_proj", .{i}, kv, fx_te_hidden, false);
        try fxLinear(t, "model.layers.{d}.self_attn.o_proj", .{i}, fx_te_hidden, q, false);
        try fxLinear(t, "model.layers.{d}.mlp.gate_proj", .{i}, 128, fx_te_hidden, false);
        try fxLinear(t, "model.layers.{d}.mlp.up_proj", .{i}, 128, fx_te_hidden, false);
        try fxLinear(t, "model.layers.{d}.mlp.down_proj", .{i}, fx_te_hidden, 128, false);
    }
}

/// A CausalConv3d weight (the loader keeps the last temporal slice) or a plain Conv2d one.
fn vaeConv(t: *sdk.tensors.Tensors, comptime fmt: []const u8, args: anytype, o: u64, i: u64, k: u64, temporal: bool) !void {
    const sc: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(k * k * i)));
    if (temporal) {
        try t.rand(fmt ++ ".weight", args, &.{ o, i, k, k, k }, .BF16, sc);
    } else {
        try t.rand(fmt ++ ".weight", args, &.{ o, i, k, k }, .BF16, sc);
    }
    try t.rand(fmt ++ ".bias", args, &.{o}, .BF16, 0.02);
}

fn vaeRes(v: *sdk.tensors.Tensors, comptime p: []const u8, args: anytype) !void {
    try v.fill(p ++ ".residual.0.gamma", args, &.{fx_vae_c}, .BF16, 1);
    try vaeConv(v, p ++ ".residual.2", args, fx_vae_c, fx_vae_c, 3, true);
    try v.fill(p ++ ".residual.3.gamma", args, &.{fx_vae_c}, .BF16, 1);
    try vaeConv(v, p ++ ".residual.6", args, fx_vae_c, fx_vae_c, 3, true);
}

fn vaeAttn(v: *sdk.tensors.Tensors, comptime p: []const u8, args: anytype) !void {
    try v.fill(p ++ ".norm.gamma", args, &.{fx_vae_c}, .BF16, 1);
    try vaeConv(v, p ++ ".to_qkv", args, 3 * fx_vae_c, fx_vae_c, 1, false);
    try vaeConv(v, p ++ ".proj", args, fx_vae_c, fx_vae_c, 1, false);
}

/// The resample entry of a stage: the decoder upsamples nearest-2x then conv2d's; the encoder strided-conv2d's.
fn vaeResample(v: *sdk.tensors.Tensors, comptime p: []const u8, args: anytype) !void {
    try vaeConv(v, p ++ ".resample.1", args, fx_vae_c, fx_vae_c, 3, false);
}

/// Both halves of the Qwen-Image VAE at one constant width (every res/shortcut would then be identity-free):
/// the full structural up/down patterns, the encoder present so `caps.img2img` is true.
fn buildVae(v: *sdk.tensors.Tensors) !void {
    try vaeConv(v, "conv2", .{}, fx_latent, fx_latent, 1, true);
    try vaeConv(v, "decoder.conv1", .{}, fx_vae_c, fx_latent, 3, true);
    try vaeRes(v, "decoder.middle.0", .{});
    try vaeAttn(v, "decoder.middle.1", .{});
    try vaeRes(v, "decoder.middle.2", .{});
    for (0..15) |i| {
        if (i == 3 or i == 7 or i == 11) try vaeResample(v, "decoder.upsamples.{d}", .{i})
        else try vaeRes(v, "decoder.upsamples.{d}", .{i});
    }
    try v.fill("decoder.head.0.gamma", .{}, &.{fx_vae_c}, .BF16, 1);
    try vaeConv(v, "decoder.head.2", .{}, 3, fx_vae_c, 3, true);

    try vaeConv(v, "conv1", .{}, 2 * fx_latent, 2 * fx_latent, 1, true);
    try vaeConv(v, "encoder.conv1", .{}, fx_vae_c, 3, 3, true);
    for (0..11) |i| {
        if (i == 2 or i == 5 or i == 8) try vaeResample(v, "encoder.downsamples.{d}", .{i})
        else try vaeRes(v, "encoder.downsamples.{d}", .{i});
    }
    try vaeRes(v, "encoder.middle.0", .{});
    try vaeAttn(v, "encoder.middle.1", .{});
    try vaeRes(v, "encoder.middle.2", .{});
    try v.fill("encoder.head.0.gamma", .{}, &.{fx_vae_c}, .BF16, 1);
    try vaeConv(v, "encoder.head.2", .{}, 2 * fx_latent, fx_vae_c, 3, true);
}

pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var dit = sdk.tensors.Tensors.init(a, 1);
    try buildDit(&dit);
    var te = sdk.tensors.Tensors.init(a, 2);
    try buildTe(&te);
    var vae = sdk.tensors.Tensors.init(a, 3);
    try buildVae(&vae);
    const cfg =
        \\{"model_type":"anima","recommended_steps":2,"recommended_cfg":1.0,
        \\"dit":{"model_channels":256,"num_heads":8,"num_blocks":2,"crossattn_emb_channels":128}}
    ;
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = cfg },
            .{ .name = "tokenizer/tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &.{}) },
            .{ .name = "t5_tokenizer/tokenizer.json", .bytes = fx_t5_json },
            .{ .name = "transformer.safetensors", .bytes = try dit.bytes() },
            .{ .name = "text_encoder.safetensors", .bytes = try te.bytes() },
            .{ .name = "vae.safetensors", .bytes = try vae.bytes() },
        }),
        .body = "{\"prompt\":\"a red cat\",\"size\":\"256x256\",\"steps\":2,\"seed\":3}",
    };
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../../sdk/testing/fixture.zig");
const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack;

test "anima: a job on the tiny pack is a 256x256 PNG" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack(@This()).open(arena.allocator());
    defer pack.close();
    const png = (try pack.run(pack.fx.body)).ok;
    try testing.expectEqual(image_pixels.Size{ .w = 256, .h = 256 }, image_pixels.nativeSize(png).?);
}

// A Cosmos/Kohya adapter keeps the checkpoint's DiT prefix on its stored module names; `Arch.generic` matches
// verbatim, so `attachLora` must resolve each module under every spelling. Red without the prefix union.
test "anima: a LoRA named under model.diffusion_model. or net. attaches to the DiT" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try MediaPack(@This()).open(a);
    defer pack.close();
    const e: *Engine = @ptrCast(@alignCast(pack.engine));

    var loras = sdk.tensors.Tensors.init(a, 9);
    try loras.rand("model.diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight", .{}, &.{ 4, fx_dim }, .BF16, 0.05);
    try loras.rand("model.diffusion_model.blocks.0.self_attn.q_proj.lora_B.weight", .{}, &.{ fx_dim, 4 }, .BF16, 0.05);
    try loras.rand("net.blocks.1.mlp.layer1.lora_A.weight", .{}, &.{ 4, fx_dim }, .BF16, 0.05);
    try loras.rand("net.blocks.1.mlp.layer1.lora_B.weight", .{}, &.{ 4 * fx_dim, 4 }, .BF16, 0.05);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "lora.safetensors", .data = try loras.bytes() });
    const pbuf = try a.alloc(u8, std.fs.max_path_bytes);
    const path = pbuf[0..try tmp.dir.realPath(testing.io, pbuf)];

    var stack: lora_mod.Stack = .{ .allocator = a };
    stack.files[0] = try lora_mod.loadFile(a, try std.fmt.allocPrint(a, "{s}/lora.safetensors", .{path}), .generic);
    stack.paths[0] = try a.dupe(u8, "lora");
    stack.scales[0] = 1;
    stack.count = 1;
    defer stack.deinit();

    try testing.expectEqual(@as(u32, 2), anima.attachLora(&e.a.dit, &stack));
    try testing.expectEqual(@as(u8, 1), e.a.dit.blocks[0].self_attn.q_proj.count);
    try testing.expectEqual(@as(u8, 1), e.a.dit.blocks[1].mlp1.count);
    anima.detachLora(&e.a.dit);
    try testing.expectEqual(@as(u8, 0), e.a.dit.blocks[0].self_attn.q_proj.count);
}

test "anima plugin: the table serves the image modality with the pack's marker; no encoder means no variation" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model_type\":\"anima\",\"recommended_cfg\":4.5}" }} };
    const dir = mem.packDir();
    try testing.expectEqual(abi.Modality.image, table.modality);
    try testing.expectEqualStrings("anima", table.name.slice());
    try testing.expectEqualStrings("transformer.safetensors", table.required_file.slice());
    try testing.expect(table.set_loras != null);
    // No edit path, so nothing may claim one.
    var c: abi.MediaCaps = .{};
    config.caps(&dir, &c);
    try testing.expect(!c.edit and c.edit_ref_cap == 0 and !c.img2img);
    try testing.expectEqual(@as(f32, 4.5), c.default_guidance);
}
