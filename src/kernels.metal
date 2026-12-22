// Metal Shading Language port of ../kernels.cu.
//
// Kernel parameter lists mirror the CUDA/HIP source: every pointer argument is
// a `device float*` (or `device int*`), every scalar is a `constant int&`,
// `constant int64_t&` (where the C source uses `long long`) or `constant float&`,
// because Metal only takes scalars by constant reference. The Metal backend
// packs arguments into the same ABI slots used by the CUDA/HIP launch path, so
// the engine calls all three backends identically.
//
// Written with `#define` helpers for thread indexing so a single template can
// be compiled by both the Apple Metal compiler (at runtime, via
// newLibraryWithSource) and, on Linux, syntax-checked by the build when clang
// is available. All math uses float; bf16 parity is obtained by explicit RNE
// rounding (`bf16_rne`), identical to the CUDA/HIP kernels.

#include <metal_stdlib>
using namespace metal;

constant uint WARP = 32;

static inline float bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;
    } else {
        u += 0x7fffu + ((u >> 16) & 1u);
    }
    u &= 0xffff0000u;
    return as_type<float>(u);
}

static inline float warp_sum(float v) {
    v += simd_shuffle_down(v, 16);
    v += simd_shuffle_down(v, 8);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}
static inline float warp_max(float v) {
    v = max(v, simd_shuffle_down(v, 16));
    v = max(v, simd_shuffle_down(v, 8));
    v = max(v, simd_shuffle_down(v, 4));
    v = max(v, simd_shuffle_down(v, 2));
    v = max(v, simd_shuffle_down(v, 1));
    return v;
}

// Shared-memory reducers: threadgroup float[32] scratch.
static inline float block_sum(float v, threadgroup float* sh, uint lid, uint lsz) {
    uint lane = lid % WARP;
    uint wid = lid / WARP;
    v = warp_sum(v);
    if (lane == 0) sh[wid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint real_nw = (uint)(lsz / WARP);
    float r = 0.f;
    if (wid == 0) {
        r = (lane < real_nw) ? sh[lane] : 0.f;
        r = warp_sum(r);
        if (lane == 0) sh[0] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

static inline float block_max(float v, threadgroup float* sh, uint lid, uint lsz) {
    uint lane = lid % WARP;
    uint wid = lid / WARP;
    v = warp_max(v);
    if (lane == 0) sh[wid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint real_nw = (uint)(lsz / WARP);
    float r = -1e38f;
    if (wid == 0) {
        r = (lane < real_nw) ? sh[lane] : -1e38f;
        r = warp_max(r);
        if (lane == 0) sh[0] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// ---------------------------------------------------------------------------
// Elementwise utilities
// ---------------------------------------------------------------------------
kernel void k_zero(device float* x [[buffer(0)]], constant int64_t& n [[buffer(1)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) x[i] = 0.f;
}
kernel void k_copy(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) dst[i] = src[i];
}
kernel void k_scale(device float* x [[buffer(0)]], constant int64_t& n [[buffer(1)]], constant float& s [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) x[i] *= s;
}
kernel void k_add_inplace(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) a[i] += b[i];
}
kernel void k_add_out(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]], constant int64_t& n [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) out[i] = a[i] + b[i];
}
kernel void k_add_scaled(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant float& alpha [[buffer(2)]], constant int64_t& n [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) a[i] += alpha * b[i];
}
kernel void k_bf16_round(device float* x [[buffer(0)]], constant int64_t& n [[buffer(1)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) x[i] = bf16_rne(x[i]);
}
kernel void k_copy_round_bf16(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) dst[i] = bf16_rne(src[i]);
}
kernel void k_add_round_bf16(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) dst[i] += bf16_rne(src[i]);
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------
kernel void k_embed_add(device float* x [[buffer(0)]], device const float* wte [[buffer(1)]], device const int* idx [[buffer(2)]], constant int& ntok [[buffer(3)]], constant int& D [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int t = (int)tg;
    if (t >= ntok) return;
    int64_t row = (int64_t)idx[t] * D;
    device float* xr = x + (int64_t)t * D;
    device const float* wr = wte + row;
    for (int d = (int)lid; d < D; d += (int)lsz) xr[d] += wr[d];
}
kernel void k_embed_bwd(device const float* dx [[buffer(0)]], device float* gwte [[buffer(1)]], device const int* idx [[buffer(2)]], constant int& ntok [[buffer(3)]], constant int& D [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int t = (int)tg;
    if (t >= ntok) return;
    int64_t row = (int64_t)idx[t] * D;
    device const float* xr = dx + (int64_t)t * D;
    device float* wr = gwte + row;
    for (int d = (int)lid; d < D; d += (int)lsz) atomic_fetch_add_explicit((device atomic_float*)(wr + d), xr[d], memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// RoPE and layout transforms
// ---------------------------------------------------------------------------
kernel void k_rope_fwd(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], device const float* cos_tab [[buffer(2)]], device const float* sin_tab [[buffer(3)]], constant int& B [[buffer(4)]], constant int& T [[buffer(5)]], constant int& H [[buffer(6)]], constant int& Dh [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int row = (int)tg;
    int d = (int)lid;
    if (d >= Dh) return;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    device const float* src = in + (int64_t)row * Dh;
    float v = src[d];
    int hlf = Dh >> 1;
    float other = (d < hlf) ? src[d + hlf] : src[d - hlf];
    float rot = (d < hlf) ? -other : other;
    float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
    int64_t o = (((int64_t)b * H + h) * T + t) * Dh + d;
    out[o] = v * c + rot * s;
}
kernel void k_rope_bwd_flat(device float* out [[buffer(0)]], device const float* grad_in [[buffer(1)]], device const float* cos_tab [[buffer(2)]], device const float* sin_tab [[buffer(3)]], constant int& B [[buffer(4)]], constant int& T [[buffer(5)]], constant int& H [[buffer(6)]], constant int& Dh [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int row = (int)tg;
    int d = (int)lid;
    if (d >= Dh) return;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    device const float* g = grad_in + (((int64_t)b * H + h) * T + t) * Dh;
    int hlf = Dh >> 1;
    float v = g[d];
    float other = (d < hlf) ? g[d + hlf] : g[d - hlf];
    float rot = (d < hlf) ? -other : other;
    float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
    out[(int64_t)row * Dh + d] = v * c - rot * s;
}
kernel void k_kv_expand(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& Nkv [[buffer(4)]], constant int& H [[buffer(5)]], constant int& Dh [[buffer(6)]], constant int& nrep [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int row = (int)tg;
    int d = (int)lid;
    if (d >= Dh) return;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    int g = h / nrep;
    int64_t src = (((int64_t)b * Nkv + g) * T + t) * Dh + d;
    out[(((int64_t)b * H + h) * T + t) * Dh + d] = in[src];
}
kernel void k_expand_flat(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& Nkv [[buffer(4)]], constant int& H [[buffer(5)]], constant int& Dh [[buffer(6)]], constant int& nrep [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int row = (int)tg;
    int d = (int)lid;
    if (d >= Dh) return;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    int g = h / nrep;
    int64_t src = (((int64_t)b * T + t) * Nkv + g) * Dh + d;
    out[(((int64_t)b * H + h) * T + t) * Dh + d] = in[src];
}
kernel void k_k_reduce_rope_bwd_flat(device float* out [[buffer(0)]], device const float* grad_in [[buffer(1)]], device const float* cos_tab [[buffer(2)]], device const float* sin_tab [[buffer(3)]], constant int& B [[buffer(4)]], constant int& T [[buffer(5)]], constant int& Nkv [[buffer(6)]], constant int& H [[buffer(7)]], constant int& Dh [[buffer(8)]], constant int& nrep [[buffer(9)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int row = (int)tg;
    int d = (int)lid;
    if (d >= Dh) return;
    int bt = row / Nkv, g = row - bt * Nkv;
    int b = bt / T, t = bt - b * T;
    int hlf = Dh >> 1;
    int dp = (d < hlf) ? d + hlf : d - hlf;
    float acc = 0.f, accp = 0.f;
    for (int r = 0; r < nrep; r++) {
        int h = g * nrep + r;
        device const float* p = grad_in + (((int64_t)b * H + h) * T + t) * Dh;
        acc += p[d];
        accp += p[dp];
    }
    float rot = (d < hlf) ? -accp : accp;
    float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
    out[(int64_t)row * Dh + d] = acc * c - rot * s;
}
kernel void k_v_reduce_flat(device float* out [[buffer(0)]], device const float* grad_in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& Nkv [[buffer(4)]], constant int& H [[buffer(5)]], constant int& Dh [[buffer(6)]], constant int& nrep [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int row = (int)tg;
    int d = (int)lid;
    if (d >= Dh) return;
    int bt = row / Nkv, g = row - bt * Nkv;
    int b = bt / T, t = bt - b * T;
    float acc = 0.f;
    for (int r = 0; r < nrep; r++) {
        int h = g * nrep + r;
        acc += grad_in[(((int64_t)b * H + h) * T + t) * Dh + d];
    }
    out[(int64_t)row * Dh + d] = acc;
}
kernel void k_oh_to_flat(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& H [[buffer(4)]], constant int& Dh [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    if (row >= B * T) return;
    int b = row / T, t = row - b * T;
    int W = H * Dh;
    device float* dst = out + (int64_t)row * W;
    for (int i = (int)lid; i < W; i += (int)lsz) {
        int h = i / Dh, d = i - h * Dh;
        dst[i] = in[(((int64_t)b * H + h) * T + t) * Dh + d];
    }
}
kernel void k_flat_to_oh(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& H [[buffer(4)]], constant int& Dh [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    if (row >= B * T) return;
    int b = row / T, t = row - b * T;
    int W = H * Dh;
    device const float* src = in + (int64_t)row * W;
    for (int i = (int)lid; i < W; i += (int)lsz) {
        int h = i / Dh, d = i - h * Dh;
        out[(((int64_t)b * H + h) * T + t) * Dh + d] = src[i];
    }
}

// ---------------------------------------------------------------------------
// LayerNorm (fp32)
// ---------------------------------------------------------------------------
kernel void k_ln_fwd(device float* out [[buffer(0)]], device float* mean_out [[buffer(1)]], device float* rstd_out [[buffer(2)]], device const float* x [[buffer(3)]], device const float* gamma [[buffer(4)]], device const float* beta [[buffer(5)]], constant int& rows [[buffer(6)]], constant int& D [[buffer(7)]], constant float& eps [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    device const float* xr = x + (int64_t)r * D;
    device float* yr = out + (int64_t)r * D;
    float s = 0.f;
    for (int d = (int)lid; d < D; d += (int)lsz) s += xr[d];
    float mean = block_sum(s, sh, lid, lsz) / (float)D;
    float v = 0.f;
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float diff = xr[d] - mean;
        v += diff * diff;
    }
    float rstd = rsqrt(block_sum(v, sh, lid, lsz) / (float)D + eps);
    if (lid == 0) { mean_out[r] = mean; rstd_out[r] = rstd; }
    for (int d = (int)lid; d < D; d += (int)lsz)
        yr[d] = (xr[d] - mean) * rstd * gamma[d] + beta[d];
}
kernel void k_ln_bwd_dx(device float* dx [[buffer(0)]], device const float* dout [[buffer(1)]], device const float* x [[buffer(2)]], device const float* mean [[buffer(3)]], device const float* rstd [[buffer(4)]], device const float* gamma [[buffer(5)]], constant int& rows [[buffer(6)]], constant int& D [[buffer(7)]], constant int& accum [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    device const float* dr = dout + (int64_t)r * D;
    device const float* xr = x + (int64_t)r * D;
    device float* orow = dx + (int64_t)r * D;
    float mu = mean[r], rs = rstd[r];
    float su = 0.f, sx = 0.f;
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float u = dr[d] * gamma[d];
        float xh = (xr[d] - mu) * rs;
        su += u;
        sx += u * xh;
    }
    float mu_u = block_sum(su, sh, lid, lsz) / (float)D;
    float mu_x = block_sum(sx, sh, lid, lsz) / (float)D;
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float u = dr[d] * gamma[d];
        float xh = (xr[d] - mu) * rs;
        float g = rs * (u - mu_u - xh * mu_x);
        if (accum) orow[d] += g; else orow[d] = g;
    }
}
// 8 row lanes x 32 cols, 256 threads.
kernel void k_ln_bwd_params(device float* g [[buffer(0)]], constant int& beta_off [[buffer(1)]], device const float* dout [[buffer(2)]], device const float* x [[buffer(3)]], device const float* mean [[buffer(4)]], device const float* rstd [[buffer(5)]], constant int& rows [[buffer(6)]], constant int& D [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float shg[8][32];
    threadgroup float shb[8][32];
    int tx = (int)(lid & 31), ty = (int)(lid >> 5);
    int col = (int)tg * 32 + tx;
    if (col >= D) return;
    float sg = 0.f, sb = 0.f;
    for (int r = ty; r < rows; r += 8) {
        float d = dout[(int64_t)r * D + col];
        float xh = (x[(int64_t)r * D + col] - mean[r]) * rstd[r];
        sg += d * xh;
        sb += d;
    }
    shg[ty][tx] = sg; shb[ty][tx] = sb;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0) {
        float gg = 0.f, bb = 0.f;
        for (int k = 0; k < 8; k++) { gg += shg[k][tx]; bb += shb[k][tx]; }
        g[col] += gg;
        g[beta_off + col] += bb;
    }
}

// ---------------------------------------------------------------------------
// Attention softmax (fp32)
// ---------------------------------------------------------------------------
kernel void k_softmax_causal(device float* s [[buffer(0)]], constant int& BH [[buffer(1)]], constant int& QS [[buffer(2)]], constant int& T [[buffer(3)]], constant int& q0 [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int row = (int)tg;
    if (row >= BH * QS) return;
    int i = row % QS;
    int allowed = q0 + i;
    if (allowed >= T) allowed = T - 1;
    device float* r = s + (int64_t)row * T;
    float mx = -1e38f;
    for (int j = (int)lid; j <= allowed; j += (int)lsz) mx = fmax(mx, r[j]);
    mx = block_max(mx, sh, lid, lsz);
    float sum = 0.f;
    for (int j = (int)lid; j <= allowed; j += (int)lsz) sum += exp(r[j] - mx);
    sum = block_sum(sum, sh, lid, lsz);
    float inv = 1.f / sum;
    for (int j = (int)lid; j <= allowed; j += (int)lsz) r[j] = exp(r[j] - mx) * inv;
    for (int j = allowed + 1 + (int)lid; j < T; j += (int)lsz) r[j] = 0.f;
}
kernel void k_softmax_causal_bwd(device float* dp [[buffer(0)]], device const float* p [[buffer(1)]], constant int& BH [[buffer(2)]], constant int& QS [[buffer(3)]], constant int& T [[buffer(4)]], constant int& q0 [[buffer(5)]], constant float& scale [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int row = (int)tg;
    if (row >= BH * QS) return;
    int i = row % QS;
    int allowed = q0 + i;
    if (allowed >= T) allowed = T - 1;
    device float* dpr = dp + (int64_t)row * T;
    device const float* pr = p + (int64_t)row * T;
    float dot = 0.f;
    for (int j = (int)lid; j <= allowed; j += (int)lsz) dot += dpr[j] * pr[j];
    dot = block_sum(dot, sh, lid, lsz);
    for (int j = (int)lid; j <= allowed; j += (int)lsz)
        dpr[j] = pr[j] * (dpr[j] - dot) * scale;
    for (int j = allowed + 1 + (int)lid; j < T; j += (int)lsz) dpr[j] = 0.f;
}

// ---------------------------------------------------------------------------
// SwiGLU
// ---------------------------------------------------------------------------
kernel void k_swiglu_fwd(device float* out [[buffer(0)]], device const float* w1 [[buffer(1)]], device const float* w2 [[buffer(2)]], constant int64_t& n [[buffer(3)]], constant int& bf16 [[buffer(4)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) {
        float a = w1[i];
        float s = a / (1.f + exp(-a));
        if (bf16) { s = bf16_rne(s); out[i] = bf16_rne(s * w2[i]); }
        else out[i] = s * w2[i];
    }
}
kernel void k_swiglu_bwd(device float* w1_io [[buffer(0)]], device float* w2_io [[buffer(1)]], device const float* da [[buffer(2)]], constant int64_t& n [[buffer(3)]], constant int& bf16 [[buffer(4)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) {
        float x = w1_io[i], y = w2_io[i], g = da[i];
        float sig = 1.f / (1.f + exp(-x));
        float s = x * sig;
        float ds = sig * (1.f + x * (1.f - sig));
        if (bf16) {
            float s_bf = bf16_rne(s);
            w1_io[i] = bf16_rne(g * y * ds);
            w2_io[i] = bf16_rne(g * s_bf);
        } else {
            w1_io[i] = g * y * ds;
            w2_io[i] = g * s;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused head cross-entropy
// ---------------------------------------------------------------------------
kernel void k_ce_grad(device float* logits [[buffer(0)]], device const int* tgt [[buffer(1)]], constant int& rows [[buffer(2)]], constant int& V [[buffer(3)]], constant float& scale [[buffer(4)]], device float* loss [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    int t = tgt[r];
    device float* lr = logits + (int64_t)r * V;
    if (t < 0) {
        for (int j = (int)lid; j < V; j += (int)lsz) lr[j] = 0.f;
        return;
    }
    float tlog = lr[t];
    float mx = -1e38f;
    for (int j = (int)lid; j < V; j += (int)lsz) mx = fmax(mx, lr[j]);
    mx = block_max(mx, sh, lid, lsz);
    float sum = 0.f;
    for (int j = (int)lid; j < V; j += (int)lsz) sum += exp(lr[j] - mx);
    sum = block_sum(sum, sh, lid, lsz);
    if (lid == 0) atomic_fetch_add_explicit((device atomic_float*)loss, (mx + log(sum) - tlog) * scale, memory_order_relaxed);
    float inv = scale / sum;
    for (int j = (int)lid; j < V; j += (int)lsz) {
        float g = exp(lr[j] - mx) * inv;
        if (j == t) g -= scale;
        lr[j] = g;
    }
}

// ---------------------------------------------------------------------------
// Gradient norm
// ---------------------------------------------------------------------------
kernel void k_sumsq(device const float* x [[buffer(0)]], constant int64_t& n [[buffer(1)]], device float* out [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float sh[32];
    float s = 0.f;
    for (int64_t i = (int64_t)tg * lsz + lid; i < n; i += (int64_t)gsz) s += x[i] * x[i];
    s = block_sum(s, sh, lid, lsz);
    if (lid == 0) atomic_fetch_add_explicit((device atomic_float*)out, s, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Head chunk pack / unpack
// ---------------------------------------------------------------------------
kernel void k_pack_rows(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& D [[buffer(4)]], constant int& t0 [[buffer(5)]], constant int& len [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    if (row >= B * len) return;
    int b = row / len, i = row - b * len;
    device const float* src = in + ((int64_t)b * T + t0 + i) * D;
    device float* dst = out + (int64_t)row * D;
    for (int d = (int)lid; d < D; d += (int)lsz) dst[d] = src[d];
}
kernel void k_unpack_rows(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& D [[buffer(4)]], constant int& t0 [[buffer(5)]], constant int& len [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    if (row >= B * len) return;
    int b = row / len, i = row - b * len;
    device float* dst = out + ((int64_t)b * T + t0 + i) * D;
    device const float* src = in + (int64_t)row * D;
    for (int d = (int)lid; d < D; d += (int)lsz) dst[d] = src[d];
}
