// Kernels for the CrowdGPT training step.
//
// This single source is compiled at runtime by NVRTC (CUDA) and hipRTC (ROCm).
// The only differences handled here are the warp shuffle intrinsic and the
// runtime-provided builtins; all kernels use portable reduction helpers so the
// same code runs on NVIDIA waves of 32 and AMD waves of 32/64.
//
// Numerical contract (fp32 mode): plain IEEE fp32 math matching the official
// client.py fp32 path.
//
// Numerical contract (bf16 mode): explicit round-to-nearest-even (RNE) to
// bfloat16 at the exact points where PyTorch autocast inserts a bf16 cast.
// All buffers stay fp32; bf16 values are stored as fp32 with the low 16
// mantissa bits cleared. This is bit-identical to PyTorch's autocast matmuls
// (bf16 operands, fp32 accumulate, bf16 output) while requiring no native
// bf16 tensor cores and only one code path across CUDA/ROCm/Metal.

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#define WARP_SHFL_DOWN(v, o) __shfl_down((v), (o))
#else
#define WARP_SHFL_DOWN(v, o) __shfl_down_sync(0xffffffffu, (v), (o))
#endif

// Round-to-nearest-even fp32 -> bf16 -> fp32 (matches torch.bfloat16 cast).
__device__ __forceinline__ float bf16_rne(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u; // quiet NaN
    } else {
        u += 0x7fffu + ((u >> 16) & 1u);
    }
    u &= 0xffff0000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ int warp_lane() {
    return (int)(threadIdx.x % (unsigned int)warpSize);
}
__device__ __forceinline__ int warp_id() {
    return (int)(threadIdx.x / (unsigned int)warpSize);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1) v += WARP_SHFL_DOWN(v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1) v = fmaxf(v, WARP_SHFL_DOWN(v, o));
    return v;
}
// blockDim must be a multiple of warpSize; sh must hold >= blockDim/warpSize floats.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    int lane = warp_lane(), wid = warp_id();
    v = warp_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    int nw = (int)(blockDim.x / (unsigned int)warpSize);
    float r = 0.f;
    if (wid == 0) {
        r = (lane < nw) ? sh[lane] : 0.f;
        r = warp_sum(r);
        if (lane == 0) sh[0] = r;
    }
    __syncthreads();
    float res = sh[0];
    __syncthreads();
    return res;
}
__device__ __forceinline__ float block_max(float v, float* sh) {
    int lane = warp_lane(), wid = warp_id();
    v = warp_max(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    int nw = (int)(blockDim.x / (unsigned int)warpSize);
    float r = 0.f;
    if (wid == 0) {
        r = (lane < nw) ? sh[lane] : -1e38f;
        r = warp_max(r);
        if (lane == 0) sh[0] = r;
    }
    __syncthreads();
    float res = sh[0];
    __syncthreads();
    return res;
}

// ---------------------------------------------------------------------------
// Elementwise utilities
// ---------------------------------------------------------------------------
extern "C" __global__ void k_zero(float* x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) x[i] = 0.f;
}
extern "C" __global__ void k_copy(float* dst, const float* src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = src[i];
}
extern "C" __global__ void k_scale(float* x, long long n, float s) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) x[i] *= s;
}
extern "C" __global__ void k_add_inplace(float* a, const float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) a[i] += b[i];
}
extern "C" __global__ void k_add_out(float* out, const float* a, const float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) out[i] = a[i] + b[i];
}
extern "C" __global__ void k_add_scaled(float* a, const float* b, float alpha, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) a[i] += alpha * b[i];
}

// bf16 rounding helpers (autocast parity).
extern "C" __global__ void k_bf16_round(float* x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) x[i] = bf16_rne(x[i]);
}
extern "C" __global__ void k_copy_round_bf16(float* dst, const float* src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = bf16_rne(src[i]);
}
// dst += bf16_rne(src): the gradient-accumulation contract of bf16 autocast
// (each micro-batch contributes its bf16-rounded gradient to fp32 masters).
extern "C" __global__ void k_add_round_bf16(float* dst, const float* src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] += bf16_rne(src[i]);
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------
// x (already holding engram term) += wte[idx[t]]
extern "C" __global__ void k_embed_add(float* x, const float* wte, const int* idx, int ntok, int D) {
    int t = blockIdx.x;
    if (t >= ntok) return;
    long long row = (long long)idx[t] * D;
    float* xr = x + (long long)t * D;
    const float* wr = wte + row;
    for (int d = threadIdx.x; d < D; d += blockDim.x) xr[d] += wr[d];
}
extern "C" __global__ void k_embed_bwd(const float* dx, float* gwte, const int* idx, int ntok, int D) {
    int t = blockIdx.x;
    if (t >= ntok) return;
    long long row = (long long)idx[t] * D;
    const float* xr = dx + (long long)t * D;
    float* wr = gwte + row;
    for (int d = threadIdx.x; d < D; d += blockDim.x) atomicAdd(wr + d, xr[d]);
}

// ---------------------------------------------------------------------------
// RoPE and layout transforms
// ---------------------------------------------------------------------------
// in: [B*T, H*Dh] contiguous q/k projection; out: [B, H, T, Dh] rotated.
extern "C" __global__ void k_rope_fwd(float* out, const float* in, const float* cos_tab, const float* sin_tab,
                                      int B, int T, int H, int Dh) {
    int row = blockIdx.x;             // row = (b*T+t)*H + h
    int d = threadIdx.x;
    if (d >= Dh) return;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    const float* src = in + (long long)row * Dh;
    float v = src[d];
    int half = Dh >> 1;
    float other = (d < half) ? src[d + half] : src[d - half];
    float rot = (d < half) ? -other : other;
    float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
    long long o = (((long long)b * H + h) * T + t) * Dh + d;
    out[o] = v * c + rot * s;
}
// grad_in: [B, H, T, Dh] rotated-layout gradient; out: [B*T, H*Dh] layout gradient (R^T applied)
extern "C" __global__ void k_rope_bwd_flat(float* out, const float* grad_in, const float* cos_tab, const float* sin_tab,
                                           int B, int T, int H, int Dh) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (d >= Dh) return;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    const float* g = grad_in + (((long long)b * H + h) * T + t) * Dh;
    int half = Dh >> 1;
    float v = g[d];
    float other = (d < half) ? g[d + half] : g[d - half];
    float rot = (d < half) ? -other : other;
    float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
    out[(long long)row * Dh + d] = v * c - rot * s;
}
// expand [B, Nkv, T, Dh] -> [B, H, T, Dh], H = Nkv * nrep (h = kv*nrep + r)
extern "C" __global__ void k_kv_expand(float* out, const float* in, int B, int T, int Nkv, int H, int Dh, int nrep) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (d >= Dh) return;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    int g = h / nrep;
    long long src = (((long long)b * Nkv + g) * T + t) * Dh + d;
    out[(((long long)b * H + h) * T + t) * Dh + d] = in[src];
}
// expand flat projection [B*T, Nkv*Dh] -> [B, H, T, Dh]
extern "C" __global__ void k_expand_flat(float* out, const float* in, int B, int T, int Nkv, int H, int Dh, int nrep) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (d >= Dh) return;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    int g = h / nrep;
    long long src = (((long long)b * T + t) * Nkv + g) * Dh + d;
    out[(((long long)b * H + h) * T + t) * Dh + d] = in[src];
}
// sum gradient over the nrep query heads per kv head and apply inverse RoPE.
extern "C" __global__ void k_k_reduce_rope_bwd_flat(float* out, const float* grad_in, const float* cos_tab, const float* sin_tab,
                                                    int B, int T, int Nkv, int H, int Dh, int nrep) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (d >= Dh) return;
    int bt = row / Nkv, g = row - bt * Nkv;
    int b = bt / T, t = bt - b * T;
    int half = Dh >> 1;
    int dp = (d < half) ? d + half : d - half;
    float acc = 0.f, accp = 0.f;
    for (int r = 0; r < nrep; r++) {
        int h = g * nrep + r;
        const float* p = grad_in + (((long long)b * H + h) * T + t) * Dh;
        acc += p[d];
        accp += p[dp];
    }
    float rot = (d < half) ? -accp : accp;
    float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
    out[(long long)row * Dh + d] = acc * c - rot * s;
}
// sum gradient over nrep query heads for V.
extern "C" __global__ void k_v_reduce_flat(float* out, const float* grad_in, int B, int T, int Nkv, int H, int Dh, int nrep) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (d >= Dh) return;
    int bt = row / Nkv, g = row - bt * Nkv;
    int b = bt / T, t = bt - b * T;
    float acc = 0.f;
    for (int r = 0; r < nrep; r++) {
        int h = g * nrep + r;
        acc += grad_in[(((long long)b * H + h) * T + t) * Dh + d];
    }
    out[(long long)row * Dh + d] = acc;
}
// [B,H,T,Dh] -> [B*T, H*Dh]
extern "C" __global__ void k_oh_to_flat(float* out, const float* in, int B, int T, int H, int Dh) {
    int row = blockIdx.x;
    if (row >= B * T) return;
    int b = row / T, t = row - b * T;
    int W = H * Dh;
    float* dst = out + (long long)row * W;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        int h = i / Dh, d = i - h * Dh;
        dst[i] = in[(((long long)b * H + h) * T + t) * Dh + d];
    }
}
// [B*T, H*Dh] -> [B,H,T,Dh]
extern "C" __global__ void k_flat_to_oh(float* out, const float* in, int B, int T, int H, int Dh) {
    int row = blockIdx.x;
    if (row >= B * T) return;
    int b = row / T, t = row - b * T;
    int W = H * Dh;
    const float* src = in + (long long)row * W;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        int h = i / Dh, d = i - h * Dh;
        out[(((long long)b * H + h) * T + t) * Dh + d] = src[i];
    }
}

// ---------------------------------------------------------------------------
// LayerNorm (always fp32 in both precisions, matching torch autocast)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_ln_fwd(float* out, float* mean_out, float* rstd_out,
                                    const float* x, const float* gamma, const float* beta,
                                    int rows, int D, float eps) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (long long)r * D;
    float* yr = out + (long long)r * D;
    float s = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s += xr[d];
    float mean = block_sum(s, sh) / (float)D;
    float v = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = xr[d] - mean;
        v += diff * diff;
    }
    float rstd = rsqrtf(block_sum(v, sh) / (float)D + eps);
    if (threadIdx.x == 0) { mean_out[r] = mean; rstd_out[r] = rstd; }
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        yr[d] = (xr[d] - mean) * rstd * gamma[d] + beta[d];
}
extern "C" __global__ void k_ln_bwd_dx(float* dx, const float* dout, const float* x,
                                       const float* mean, const float* rstd, const float* gamma,
                                       int rows, int D, int accum) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* dr = dout + (long long)r * D;
    const float* xr = x + (long long)r * D;
    float* orow = dx + (long long)r * D;
    float mu = mean[r], rs = rstd[r];
    float su = 0.f, sx = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float u = dr[d] * gamma[d];
        float xh = (xr[d] - mu) * rs;
        su += u;
        sx += u * xh;
    }
    float mu_u = block_sum(su, sh) / (float)D;
    float mu_x = block_sum(sx, sh) / (float)D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float u = dr[d] * gamma[d];
        float xh = (xr[d] - mu) * rs;
        float g = rs * (u - mu_u - xh * mu_x);
        if (accum) orow[d] += g; else orow[d] = g;
    }
}
// dgamma[d] += sum_r dout[r,d]*xhat[r,d]; dbeta[d] += sum_r dout[r,d]
extern "C" __global__ void k_ln_bwd_params(float* g, int beta_off, const float* dout, const float* x,
                                           const float* mean, const float* rstd, int rows, int D) {
    __shared__ float shg[8][32];
    __shared__ float shb[8][32];
    int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    int col = blockIdx.x * 32 + tx;
    if (col >= D) return;
    float sg = 0.f, sb = 0.f;
    for (int r = ty; r < rows; r += 8) {
        float d = dout[(long long)r * D + col];
        float xh = (x[(long long)r * D + col] - mean[r]) * rstd[r];
        sg += d * xh;
        sb += d;
    }
    shg[ty][tx] = sg; shb[ty][tx] = sb;
    __syncthreads();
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
extern "C" __global__ void k_softmax_causal(float* s, int BH, int QS, int T, int q0) {
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= BH * QS) return;
    int i = row % QS;
    int allowed = q0 + i;
    if (allowed >= T) allowed = T - 1;
    float* r = s + (long long)row * T;
    float mx = -1e38f;
    for (int j = threadIdx.x; j <= allowed; j += blockDim.x) mx = fmaxf(mx, r[j]);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int j = threadIdx.x; j <= allowed; j += blockDim.x) sum += expf(r[j] - mx);
    sum = block_sum(sum, sh);
    float inv = 1.f / sum;
    for (int j = threadIdx.x; j <= allowed; j += blockDim.x) r[j] = expf(r[j] - mx) * inv;
    for (int j = allowed + 1 + threadIdx.x; j < T; j += blockDim.x) r[j] = 0.f;
}
extern "C" __global__ void k_softmax_causal_bwd(float* dp, const float* p, int BH, int QS, int T, int q0, float scale) {
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= BH * QS) return;
    int i = row % QS;
    int allowed = q0 + i;
    if (allowed >= T) allowed = T - 1;
    float* dpr = dp + (long long)row * T;
    const float* pr = p + (long long)row * T;
    float dot = 0.f;
    for (int j = threadIdx.x; j <= allowed; j += blockDim.x) dot += dpr[j] * pr[j];
    dot = block_sum(dot, sh);
    for (int j = threadIdx.x; j <= allowed; j += blockDim.x)
        dpr[j] = pr[j] * (dpr[j] - dot) * scale;
    for (int j = allowed + 1 + threadIdx.x; j < T; j += blockDim.x) dpr[j] = 0.f;
}

// ---------------------------------------------------------------------------
// SwiGLU (bf16 flag reproduces autocast's rounded silu/mul)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_swiglu_fwd(float* out, const float* w1, const float* w2, long long n, int bf16) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float a = w1[i];
        float s = a / (1.f + expf(-a));
        if (bf16) { s = bf16_rne(s); out[i] = bf16_rne(s * w2[i]); }
        else out[i] = s * w2[i];
    }
}
extern "C" __global__ void k_swiglu_bwd(float* w1_io, float* w2_io, const float* da, long long n, int bf16) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float x = w1_io[i], y = w2_io[i], g = da[i];
        float sig = 1.f / (1.f + expf(-x));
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
extern "C" __global__ void k_ce_grad(float* logits, const int* tgt, int rows, int V, float scale, float* loss) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    int t = tgt[r];
    float* lr = logits + (long long)r * V;
    if (t < 0) {
        for (int j = threadIdx.x; j < V; j += blockDim.x) lr[j] = 0.f;
        return;
    }
    float tlog = lr[t];
    float mx = -1e38f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) mx = fmaxf(mx, lr[j]);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) sum += expf(lr[j] - mx);
    sum = block_sum(sum, sh);
    if (threadIdx.x == 0) atomicAdd(loss, (mx + logf(sum) - tlog) * scale);
    float inv = scale / sum;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float g = expf(lr[j] - mx) * inv;
        if (j == t) g -= scale;
        lr[j] = g;
    }
}

// ---------------------------------------------------------------------------
// Gradient norm
// ---------------------------------------------------------------------------
extern "C" __global__ void k_sumsq(const float* x, long long n, float* out) {
    __shared__ float sh[32];
    float s = 0.f;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) s += x[i] * x[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) atomicAdd(out, s);
}

// ---------------------------------------------------------------------------
// Head chunk pack / unpack
// ---------------------------------------------------------------------------
extern "C" __global__ void k_pack_rows(float* out, const float* in, int B, int T, int D, int t0, int len) {
    int row = blockIdx.x;
    if (row >= B * len) return;
    int b = row / len, i = row - b * len;
    const float* src = in + ((long long)b * T + t0 + i) * D;
    float* dst = out + (long long)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}
extern "C" __global__ void k_unpack_rows(float* out, const float* in, int B, int T, int D, int t0, int len) {
    int row = blockIdx.x;
    if (row >= B * len) return;
    int b = row / len, i = row - b * len;
    float* dst = out + ((long long)b * T + t0 + i) * D;
    const float* src = in + (long long)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}
