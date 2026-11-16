//! Anima's claims, caps and bills: MLX-free (discovery and admission run them with no device). The pack is the flat
//! layout `scripts/convert_anima_weights.py` writes: three root shards, `tokenizer/` and `t5_tokenizer/`, and a
//! config.json naming the variant's recommended steps and CFG scale.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const pack_claims = @import("../../sdk/media/pack_claims.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "anima",
    .kind = .media,
    .claims = &model_types,
};

pub const model_types = [_][]const u8{"anima"};

/// The DiT + adapter shard, which the converter writes last: until it lands the pack is incomplete.
pub const required_file = "transformer.safetensors";

/// comfy's `model_detection.py` caps every cosmos_predict2/anima checkpoint at 240 latent pixels; x8 (the VAE's
/// downsample) is what the DiT's RoPE extrapolation was calibrated against.
pub const max_dim = 1920;
/// Steps when neither the request nor the pack names any.
pub const default_steps = 10;

/// The three shards `Engine.load` opens, by name: a stray `.safetensors` in the pack is not billed.
const shards = [_][]const u8{ "transformer.safetensors", "text_encoder.safetensors", "vae.safetensors" };

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = dir;
    if (std.mem.eql(u8, model_type.slice(), "anima")) return .by_type;
    return .no;
}

/// Variation rides the VAE encoder, which the Qwen-Image VAE the converter copies ships beside the decoder. The CFG
/// scale a pack recommends is its own (`recommended_cfg`): Turbo's 1.0 runs one forward per step, a base's 4.5 two.
pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{
        .img2img = rootShardNames(dir, "vae.safetensors", "encoder.conv1"),
        .guidance = true,
        .default_guidance = recommended(dir, "recommended_cfg") orelse 1,
        .max_dim = max_dim,
        .lora_arch = .of("generic"),
    };
}

/// `config.json`'s number at `key` (the variant's recommendation), or null.
fn recommended(dir: *const abi.PackDir, key: []const u8) ?f32 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = pack_claims.readJson(arena.allocator(), dir, "config.json") orelse return null;
    const n = pack_claims.path(v, &.{key}) orelse return null;
    return switch (n) {
        .integer => |x| @floatFromInt(x),
        .float => |x| @floatCast(x),
        else => null,
    };
}

/// The steps a pack recommends for its variant; 0 = none named.
pub fn recommendedSteps(dir: *const abi.PackDir) u32 {
    const v = recommended(dir, "recommended_steps") orelse return 0;
    return @intFromFloat(@max(v, 0));
}

/// Whether a root shard's header names a tensor containing `needle` (its weights are never read).
fn rootShardNames(dir: *const abi.PackDir, rel: []const u8, needle: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const buf = arena.allocator().alloc(u8, 16 << 20) catch return false;
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, .of(rel), buf.ptr, buf.len, &len).isOk()) return false;
    return std.mem.indexOf(u8, buf[0..len], needle) != null;
}

/// The load peak: the weights as they stay resident plus a default-canvas job's transient (as `moss_image` bills, so
/// a request at the default size never has to reserve again). The engine runs f32 end to end and upcasts every
/// weight at load, so a bf16 shard bills at TWICE its file bytes: element counts at 4 bytes, from each header.
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    var total: u64 = 0;
    for (shards) |rel| total += residentF32(dir, rel);
    if (total == 0) return 0; // an unreadable pack must never block the load
    return total + transientBytes(1024, 1024);
}

/// The decoder's last stage holds the f32 frame at FULL resolution (its 128-channel output stage) and anima's VAE is
/// NOT banded, so a job's transient is linear in its canvas: three live 128-channel planes, the 16-channel latent
/// and the copies the sampler and the denormalize hold, plus the DiT's block temporaries and the 512-token context.
/// Structural, not profiled — band the decode or measure per stage before trusting it at 1920.
const job_base_bytes: u64 = 256 << 20;
const decode_plane_bytes: u64 = 128 * 4;

pub fn transientBytes(w: u32, h: u32) u64 {
    const px: u64 = @as(u64, w) * h;
    const latent: u64 = px / 64 * 16 * 4;
    return job_base_bytes + px * decode_plane_bytes * 3 + latent * 6;
}

fn residentF32(dir: *const abi.PackDir, rel: []const u8) u64 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const buf = a.alloc(u8, 16 << 20) catch return 0;
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, .of(rel), buf.ptr, buf.len, &len).isOk()) return 0;
    const h = std.json.parseFromSliceLeaky(std.json.Value, a, buf[0..len], .{}) catch return 0;
    if (h != .object) return 0;
    var total: u64 = 0;
    var it = h.object.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
        const t = e.value_ptr.*;
        if (t != .object) continue;
        const shape = t.object.get("shape") orelse continue;
        if (shape != .array) continue;
        var n: u64 = 1;
        for (shape.array.items) |d| {
            if (d != .integer) {
                n = 0;
                break;
            }
            n *= @intCast(@max(d.integer, 0));
        }
        total += n * 4;
    }
    return total;
}

/// A canvas bigger than the default one, priced above what the load already reserved for one.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = dir;
    _ = m;
    const b = jobDims(body.slice()) orelse return 0;
    return transientBytes(b.w, b.h) -| transientBytes(1024, 1024);
}

/// The request's output size, already on the /8 grid the pipeline works at; null for a body that does not parse.
/// The same sizing `plugin.step` applies: a multiple of 16 inside comfy's 1920 cap.
fn jobDims(json: []const u8) ?struct { w: u32, h: u32 } {
    const image_request = @import("../../sdk/media/image_request.zig");
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), json, .{}) catch return null;
    if (parsed != .object) return null;
    const spec: image_request.Spec = .{ .img2img = true, .guidance = true };
    // A placeholder upload: `parse` refuses a variation body with no input to name, and a bill must size that job
    // too. The bytes are irrelevant here — only the output grid is read back.
    return switch (image_request.parse(.{ .obj = parsed.object }, &.{""}, spec)) {
        .ok => |j| blk: {
            const fit = image_request.fitWithinCap(image_request.clamp16(j.req_w), image_request.clamp16(j.req_h), max_dim);
            break :blk .{ .w = fit.w, .h = fit.h };
        },
        .bad => null,
    };
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../../sdk/testing/fixture.zig");
const tensors = @import("../../sdk/testing/tensors.zig");

fn pack(a: std.mem.Allocator, vae_encoder: bool) !fixture.MemDir {
    var vae = tensors.Tensors.init(a, 1);
    try vae.rand("decoder.conv_in.weight", .{}, &.{ 4, 3, 3 }, .BF16, 1); // 36 elements -> 144 f32 bytes
    if (vae_encoder) try vae.rand("encoder.conv1.weight", .{}, &.{ 4, 3, 3 }, .BF16, 1);
    const vae_bytes = try vae.bytes();
    var te = tensors.Tensors.init(a, 2);
    try te.rand("model.layers.0.self_attn.q_proj.weight", .{}, &.{ 8, 8 }, .BF16, 1); // 64 -> 256
    const te_bytes = try te.bytes();
    var d = tensors.Tensors.init(a, 3);
    try d.rand("model.diffusion_model.x.weight", .{}, &.{ 16 }, .BF16, 1); // 16 -> 64
    // The files slice must live in `a`, not in this frame: a returned `&.{...}` slice dangles.
    const files = try a.dupe(fixture.File, &.{
        .{ .name = "config.json", .bytes = "{\"model_type\":\"anima\",\"variant\":\"turbo-v1.1\",\"recommended_steps\":10,\"recommended_cfg\":1.0}" },
        .{ .name = "vae.safetensors", .bytes = vae_bytes },
        .{ .name = "text_encoder.safetensors", .bytes = te_bytes },
        .{ .name = "transformer.safetensors", .bytes = try d.bytes() },
    });
    return .{ .files = files };
}

test "anima config: claimed by type; caps read the VAE encoder and the pack's CFG" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const mem = try pack(arena.allocator(), true);
    const dir = mem.packDir();
    try testing.expectEqual(abi.Claim.by_type, claims(.of("anima"), &dir));
    try testing.expectEqual(abi.Claim.no, claims(.of("flux2"), &dir));
    var c: abi.MediaCaps = .{};
    caps(&dir, &c);
    try testing.expect(c.img2img and c.guidance and !c.edit);
    try testing.expectEqual(@as(f32, 1.0), c.default_guidance);
    try testing.expectEqual(@as(u32, 1920), c.max_dim);
    try testing.expectEqualStrings("generic", c.lora_arch.slice());
    try testing.expectEqual(@as(u32, 10), recommendedSteps(&dir));

    const no_enc = try pack(arena.allocator(), false);
    var c2: abi.MediaCaps = .{};
    caps(&no_enc.packDir(), &c2);
    try testing.expect(!c2.img2img);
}

test "anima config: a bf16 pack bills its weights at their f32 resident size, not their file bytes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const mem = try pack(arena.allocator(), true);
    const dir = mem.packDir();
    // (36 + 36 + 64 + 16) elements upcast to f32; file bytes are half that at bf16. Plus the default canvas the
    // load reserves a transient for.
    const weights: u64 = (36 + 36 + 64 + 16) * 4;
    try testing.expectEqual(weights + transientBytes(1024, 1024), billLoad(&dir, &.{}));
}

test "anima config: a request is priced by its canvas over the default one, variation bodies included" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const dir = (try pack(arena.allocator(), true)).packDir();
    const bill = struct {
        fn f(d: *const abi.PackDir, json: []const u8) u64 {
            return billRequest(d, &.{}, .of(json));
        }
    }.f;
    // At or under the default canvas the load already reserved the transient.
    try testing.expectEqual(@as(u64, 0), bill(&dir, "{\"prompt\":\"a\",\"size\":\"512x512\"}"));
    const big = bill(&dir, "{\"prompt\":\"a\",\"size\":\"1536x1536\"}");
    try testing.expectEqual(transientBytes(1536, 1536) - transientBytes(1024, 1024), big);
    try testing.expect(big > 0);
    // A variation job carries an 'image' the bill never sees decoded; it must still be priced.
    try testing.expectEqual(big, bill(&dir, "{\"prompt\":\"a\",\"mode\":\"variation\",\"image\":\"x\",\"strength\":0.5,\"size\":\"1536x1536\"}"));
    try testing.expectEqual(@as(u64, 0), bill(&dir, "{"));
}
