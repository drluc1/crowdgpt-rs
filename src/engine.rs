use anyhow::{anyhow, bail, Result};
use cudarc::driver::{CudaSlice, CudaView};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

use crate::cuda::Gpu;
use crate::gemm;
use crate::params::*;

pub const EMB_SHARED: f32 = 0.1;

fn grid_for(n: usize) -> u32 {
    let blocks = n.div_ceil(256).max(1);
    blocks.min(4096) as u32
}

fn k_zero(gpu: &Gpu, x: &mut CudaSlice<f32>, n: usize) {
    let n64 = n as i64;
    crate::klaunch!(
        gpu,
        "k_zero",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &mut *x,
        &n64
    );
}

fn k_copy(gpu: &Gpu, dst: &mut CudaSlice<f32>, src: &CudaSlice<f32>, n: usize) {
    let n64 = n as i64;
    crate::klaunch!(
        gpu,
        "k_copy",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &mut *dst,
        &*src,
        &n64
    );
}

fn k_scale(gpu: &Gpu, x: &mut CudaSlice<f32>, n: usize, s: f32) {
    let n64 = n as i64;
    crate::klaunch!(
        gpu,
        "k_scale",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &mut *x,
        &n64,
        &s
    );
}

fn k_add_inplace(gpu: &Gpu, a: &mut CudaSlice<f32>, b: &CudaSlice<f32>, n: usize) {
    let n64 = n as i64;
    crate::klaunch!(
        gpu,
        "k_add_inplace",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &mut *a,
        &*b,
        &n64
    );
}

fn op_swiglu_fwd(gpu: &Gpu, out: &mut CudaSlice<f32>, w1: &CudaSlice<f32>, w2: &CudaSlice<f32>, n: usize) {
    let n64 = n as i64;
    crate::klaunch!(
        gpu,
        "k_swiglu_fwd",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &mut *out,
        &*w1,
        &*w2,
        &n64
    );
}

fn op_swiglu_bwd(gpu: &Gpu, w1: &mut CudaSlice<f32>, w2: &mut CudaSlice<f32>, da: &CudaSlice<f32>, n: usize) {
    let n64 = n as i64;
    crate::klaunch!(
        gpu,
        "k_swiglu_bwd",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &mut *w1,
        &mut *w2,
        &*da,
        &n64
    );
}

fn op_ln_fwd(
    gpu: &Gpu,
    out: &mut CudaSlice<f32>,
    mean: &mut CudaSlice<f32>,
    rstd: &mut CudaSlice<f32>,
    x: &CudaSlice<f32>,
    gamma: &CudaView<f32>,
    beta: &CudaView<f32>,
    rows: usize,
) {
    let eps = LN_EPS;
    crate::klaunch!(
        gpu,
        "k_ln_fwd",
        (rows as u32, 1, 1),
        (256, 1, 1),
        &mut *out,
        &mut *mean,
        &mut *rstd,
        &*x,
        gamma,
        beta,
        &(rows as i32),
        &(DIM as i32),
        &eps
    );
}

fn op_ln_bwd_dx(
    gpu: &Gpu,
    dx: &mut CudaSlice<f32>,
    dout: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    mean: &CudaSlice<f32>,
    rstd: &CudaSlice<f32>,
    gamma: &CudaView<f32>,
    rows: usize,
    accum: i32,
) {
    crate::klaunch!(
        gpu,
        "k_ln_bwd_dx",
        (rows as u32, 1, 1),
        (256, 1, 1),
        &mut *dx,
        &*dout,
        &*x,
        &*mean,
        &*rstd,
        gamma,
        &(rows as i32),
        &(DIM as i32),
        &accum
    );
}

#[allow(clippy::too_many_arguments)]
fn op_ln_bwd_params(
    gpu: &Gpu,
    g: &mut CudaSlice<f32>,
    p_gamma: P,
    p_beta: P,
    dout: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    mean: &CudaSlice<f32>,
    rstd: &CudaSlice<f32>,
    rows: usize,
) {
    let grid = (DIM.div_ceil(32)) as u32;
    let beta_off = (p_beta.off - p_gamma.off) as i32;
    let mut gv = g.slice_mut(p_gamma.off..p_beta.off + p_beta.len);
    crate::klaunch!(
        gpu,
        "k_ln_bwd_params",
        (grid, 1, 1),
        (256, 1, 1),
        &mut gv,
        &beta_off,
        &*dout,
        &*x,
        &*mean,
        &*rstd,
        &(rows as i32),
        &(DIM as i32)
    );
}

pub struct Scratch {
    pub ckpt: Vec<CudaSlice<f32>>, // NL+1 x [NT, DIM]
    pub ln_a: CudaSlice<f32>,
    pub mean1: CudaSlice<f32>,
    pub rstd1: CudaSlice<f32>,
    pub q_rot: CudaSlice<f32>,
    pub k_rot: CudaSlice<f32>, // NT * KV_DIM
    pub k_exp: CudaSlice<f32>,
    pub v_exp: CudaSlice<f32>,
    pub o: CudaSlice<f32>,
    pub o_flat: CudaSlice<f32>,
    pub x1: CudaSlice<f32>,
    pub ln_b: CudaSlice<f32>,
    pub mean2: CudaSlice<f32>,
    pub rstd2: CudaSlice<f32>,
    pub u1: CudaSlice<f32>,
    pub u2: CudaSlice<f32>,
    pub z: CudaSlice<f32>,
    pub scores: CudaSlice<f32>,
    pub dp: CudaSlice<f32>,
    pub dq_rot: CudaSlice<f32>,
    pub dk_exp: CudaSlice<f32>,
    pub dv_exp: CudaSlice<f32>,
    pub dq_flat: CudaSlice<f32>,
    pub dk_flat: CudaSlice<f32>, // NT * KV_DIM
    pub dv_flat: CudaSlice<f32>, // NT * KV_DIM
    pub t1: CudaSlice<f32>,
    pub t2: CudaSlice<f32>,
    pub t3: CudaSlice<f32>,
    pub mean_f: CudaSlice<f32>,
    pub rstd_f: CudaSlice<f32>,
    pub x_ids: CudaSlice<i32>,
    pub logits: CudaSlice<f32>,
    pub x_chunk: CudaSlice<f32>,
    pub dx_chunk: CudaSlice<f32>,
    pub y_chunk: CudaSlice<i32>,
    pub loss_val: CudaSlice<f32>,
    pub norm_val: CudaSlice<f32>,
    pub cos: CudaSlice<f32>,
    pub sin: CudaSlice<f32>,
}

fn alloc0(gpu: &Gpu, n: usize) -> Result<CudaSlice<f32>> {
    gpu.stream
        .alloc_zeros::<f32>(n)
        .map_err(|e| anyhow!("alloc_zeros f32[{n}]: {e}"))
}

impl Scratch {
    fn new(gpu: &Gpu, b: usize, t: usize) -> Result<Self> {
        let nt = b * t;
        let bh = b * N_HEADS;
        let mut ckpt = Vec::with_capacity(N_LAYERS + 1);
        for _ in 0..=N_LAYERS {
            ckpt.push(alloc0(gpu, nt * DIM)?);
        }
        let max_head_rows = b * LOSS_CHUNK.min(t);
        let cos_host = precompute_cos();
        let sin_host = precompute_sin();
        let cos = gpu.stream.clone_htod(&cos_host)?;
        let sin = gpu.stream.clone_htod(&sin_host)?;
        let x_ids = gpu
            .stream
            .alloc_zeros::<i32>(nt)
            .map_err(|e| anyhow!("alloc_zeros i32 ids: {e}"))?;
        let y_chunk = gpu
            .stream
            .alloc_zeros::<i32>(max_head_rows)
            .map_err(|e| anyhow!("alloc_zeros i32 y_chunk: {e}"))?;
        Ok(Self {
            ckpt,
            ln_a: alloc0(gpu, nt * DIM)?,
            mean1: alloc0(gpu, nt)?,
            rstd1: alloc0(gpu, nt)?,
            q_rot: alloc0(gpu, nt * DIM)?,
            k_rot: alloc0(gpu, nt * KV_DIM)?,
            k_exp: alloc0(gpu, nt * DIM)?,
            v_exp: alloc0(gpu, nt * DIM)?,
            o: alloc0(gpu, nt * DIM)?,
            o_flat: alloc0(gpu, nt * DIM)?,
            x1: alloc0(gpu, nt * DIM)?,
            ln_b: alloc0(gpu, nt * DIM)?,
            mean2: alloc0(gpu, nt)?,
            rstd2: alloc0(gpu, nt)?,
            u1: alloc0(gpu, nt * MLP_HIDDEN)?,
            u2: alloc0(gpu, nt * MLP_HIDDEN)?,
            z: alloc0(gpu, nt * MLP_HIDDEN)?,
            scores: alloc0(gpu, bh * ATTN_QS * t)?,
            dp: alloc0(gpu, bh * ATTN_QS * t)?,
            dq_rot: alloc0(gpu, nt * DIM)?,
            dk_exp: alloc0(gpu, nt * DIM)?,
            dv_exp: alloc0(gpu, nt * DIM)?,
            dq_flat: alloc0(gpu, nt * DIM)?,
            dk_flat: alloc0(gpu, nt * KV_DIM)?,
            dv_flat: alloc0(gpu, nt * KV_DIM)?,
            t1: alloc0(gpu, nt * DIM)?,
            t2: alloc0(gpu, nt * DIM)?,
            t3: alloc0(gpu, nt * DIM)?,
            mean_f: alloc0(gpu, nt)?,
            rstd_f: alloc0(gpu, nt)?,
            x_ids,
            logits: alloc0(gpu, max_head_rows * VOCAB)?,
            x_chunk: alloc0(gpu, max_head_rows * DIM)?,
            dx_chunk: alloc0(gpu, max_head_rows * DIM)?,
            y_chunk,
            loss_val: alloc0(gpu, 1)?,
            norm_val: alloc0(gpu, 1)?,
            cos,
            sin,
        })
    }
}

fn precompute_cos() -> Vec<f32> {
    let mut out = vec![0f32; MAX_SEQ * HEAD_DIM];
    for t in 0..MAX_SEQ {
        for j in 0..(HEAD_DIM / 2) {
            let inv = 1.0f32 / 10000f32.powf((2 * j) as f32 / HEAD_DIM as f32);
            let e = t as f32 * inv;
            let c = e.cos();
            out[t * HEAD_DIM + j] = c;
            out[t * HEAD_DIM + j + HEAD_DIM / 2] = c;
        }
    }
    out
}

fn precompute_sin() -> Vec<f32> {
    let mut out = vec![0f32; MAX_SEQ * HEAD_DIM];
    for t in 0..MAX_SEQ {
        for j in 0..(HEAD_DIM / 2) {
            let inv = 1.0f32 / 10000f32.powf((2 * j) as f32 / HEAD_DIM as f32);
            let e = t as f32 * inv;
            let s = e.sin();
            out[t * HEAD_DIM + j] = s;
            out[t * HEAD_DIM + j + HEAD_DIM / 2] = s;
        }
    }
    out
}

pub struct Params {
    pub w: CudaSlice<f32>,
    pub g: CudaSlice<f32>,
    pub offs: ModelOffsets,
}

pub struct Engine {
    pub gpu: Gpu,
    pub params: Params,
    pub scratch: Scratch,
    pub grad_a: CudaSlice<f32>,
    pub grad_b: CudaSlice<f32>,
    pub engram_table: Vec<f32>,
    pub engram_grads: HashMap<u32, Vec<f32>>,
    pub engram_slot: Vec<i32>,
    pub engram_m: Vec<Vec<f32>>,
    pub engram_v: Vec<Vec<f32>>,
    pub engram_t: u64,
    pub w_host: Vec<f32>,
    pub m_host: Option<Vec<f32>>,
    pub v_host: Option<Vec<f32>>,
    pub opt_t: u64,
    pub lr: f32,
    pub eng_lr: f32,
    pub warmup_steps: u64,
    pub emb_beta: f32,
    pub eng_buf: Vec<f32>,
    pub batch: usize,
    pub seq: usize,
    pub nt: usize,
    pub rng: u64,
    pub use_engram: bool,
}

fn upload_model(gpu: &Gpu, w_host: &[f32]) -> Result<CudaSlice<f32>> {
    let n = w_host.len();
    let mut w_gpu = gpu.stream.alloc_zeros::<f32>(n)?;
    let chunk_elems = 8 * 1024 * 1024usize;
    let mut start = 0usize;
    while start < n {
        let count = chunk_elems.min(n - start);
        let mut dst = w_gpu.slice_mut(start..start + count);
        gpu.stream
            .memcpy_htod(&w_host[start..start + count], &mut dst)?;
        start += count;
    }
    Ok(w_gpu)
}

impl Engine {
    pub fn new(gpu: Gpu, model_path: &Path, engram_path: &Path, batch: usize, seq: usize, seed: u64) -> Result<Self> {
        Self::check_dims(batch, seq)?;
        let (w, w_host) = load_model_safetensors(&gpu, model_path)?;
        let engram_table = load_engram_safetensors(engram_path)?;
        Self::from_loaded(gpu, w, w_host, engram_table, true, batch, seq, seed)
    }

    pub fn new_no_engram(gpu: Gpu, model_path: &Path, batch: usize, seq: usize, seed: u64) -> Result<Self> {
        Self::check_dims(batch, seq)?;
        let (w, w_host) = load_model_safetensors(&gpu, model_path)?;
        Self::from_loaded(gpu, w, w_host, Vec::new(), false, batch, seq, seed)
    }

    /// Build the engine from in-memory base tensors (the coordinator's inline
    /// bf16 weight stream, used when Hugging Face downloads are unavailable).
    pub fn from_flat(
        gpu: Gpu,
        model_base: &FlatSafetensors,
        engram_base: Option<&FlatSafetensors>,
        batch: usize,
        seq: usize,
        seed: u64,
    ) -> Result<Self> {
        Self::check_dims(batch, seq)?;
        let n = model_base.numel();
        if n != EXPECTED_MODEL_NUMEL {
            bail!("model size mismatch: got {n}, expected {EXPECTED_MODEL_NUMEL}");
        }
        let mut w_host = vec![0f32; n];
        const CH: usize = 8 * 1024 * 1024;
        let mut off = 0usize;
        while off < n {
            let c = CH.min(n - off);
            model_base.read_f32(off, &mut w_host[off..off + c])?;
            off += c;
        }
        let w = upload_model(&gpu, &w_host)?;
        let (engram_table, use_engram) = match engram_base {
            Some(b) => {
                if b.numel() != EXPECTED_ENGRAM_NUMEL {
                    bail!(
                        "engram size mismatch: got {}, expected {EXPECTED_ENGRAM_NUMEL}",
                        b.numel()
                    );
                }
                let mut t = vec![0f32; b.numel()];
                let mut o = 0usize;
                while o < t.len() {
                    let c = CH.min(t.len() - o);
                    b.read_f32(o, &mut t[o..o + c])?;
                    o += c;
                }
                (t, true)
            }
            None => (Vec::new(), false),
        };
        Self::from_loaded(gpu, w, w_host, engram_table, use_engram, batch, seq, seed)
    }

    fn check_dims(batch: usize, seq: usize) -> Result<()> {
        if seq == 0 || seq > MAX_SEQ {
            bail!("seq must be in 1..={MAX_SEQ}");
        }
        if batch == 0 {
            bail!("batch must be >= 1");
        }
        Ok(())
    }

    fn from_loaded(
        gpu: Gpu,
        w: CudaSlice<f32>,
        w_host: Vec<f32>,
        engram_table: Vec<f32>,
        use_engram: bool,
        batch: usize,
        seq: usize,
        seed: u64,
    ) -> Result<Self> {
        let offs = ModelOffsets::new();
        let mut g = gpu
            .stream
            .alloc_zeros::<f32>(offs.total)
            .map_err(|e| anyhow!("alloc grads: {e}"))?;
        let _ = &mut g;
        let scratch = Scratch::new(&gpu, batch, seq)?;
        let nt = batch * seq;
        let grad_a = alloc0(&gpu, nt * DIM)?;
        let grad_b = alloc0(&gpu, nt * DIM)?;
        let eng_buf = vec![0f32; nt * DIM];
        gpu.sync()?;
        Ok(Self {
            gpu,
            params: Params { w, g, offs },
            scratch,
            grad_a,
            grad_b,
            engram_table,
            engram_grads: HashMap::new(),
            engram_slot: vec![-1; ENGRAM_BUCKETS],
            engram_m: Vec::new(),
            engram_v: Vec::new(),
            engram_t: 0,
            w_host,
            m_host: None,
            v_host: None,
            opt_t: 0,
            lr: BASE_LR,
            eng_lr: ENG_LR,
            warmup_steps: 0,
            emb_beta: EMB_SHARED,
            eng_buf,
            batch,
            seq,
            nt,
            rng: seed.max(1),
            use_engram,
        })
    }

    /// Configure the optimizer for a CrowdGPT training task.
    pub fn configure(&mut self, lr: f32, warmup_steps: u64, emb_beta: f32) {
        self.lr = lr;
        self.eng_lr = lr;
        self.warmup_steps = warmup_steps;
        self.emb_beta = emb_beta;
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }

    pub fn fill_random(&mut self, out: &mut [i32]) {
        for v in out.iter_mut() {
            let r = self.next_u64();
            *v = (r % VOCAB as u64) as i32;
        }
    }

    #[allow(dead_code)]
    pub fn zero_grads(&mut self) {
        k_zero(&self.gpu, &mut self.params.g, self.params.offs.total);
        self.engram_grads.clear();
    }

    pub fn micro_step(&mut self, x: &[i32], y: &[i32], ls: f32) -> Result<f32> {
        let nt = self.nt;
        if x.len() != nt || y.len() != nt {
            bail!("x/y length {} {} != {}", x.len(), y.len(), nt);
        }
        let b = self.batch;
        let t = self.seq;

        // ---- Engram forward on host + build hash rows ----
        let mut hi_rows = vec![0u32; nt];
        if self.use_engram {
            for bi in 0..b {
                for ti in 0..t {
                    let idx = bi * t + ti;
                    let prev = if ti == 0 { 0u64 } else { x[idx - 1] as u64 };
                    let tok = x[idx] as u64;
                    hi_rows[idx] =
                        ((prev * 1_000_003u64 + tok) % ENGRAM_BUCKETS as u64) as u32;
                }
            }
            let table = &self.engram_table;
            self.eng_buf
                .par_chunks_mut(DIM)
                .enumerate()
                .for_each(|(i, dst)| {
                    let r = hi_rows[i] as usize;
                    dst.copy_from_slice(&table[r * DIM..(r + 1) * DIM]);
                });
        } else {
            self.eng_buf.par_chunks_mut(DIM).for_each(|dst| dst.fill(0.0));
        }

        // Destructure to satisfy the borrow checker across the whole step.
        let Engine {
            gpu,
            params,
            scratch,
            grad_a,
            grad_b,
            engram_grads,
            eng_buf,
            ..
        } = self;
        let Params { w, g, offs } = params;
        let w: &CudaSlice<f32> = &*w;
        let g: &mut CudaSlice<f32> = &mut *g;

        // Upload token ids and engram contribution into ckpt[0].
        gpu.stream.memcpy_htod(x, &mut scratch.x_ids)?;
        gpu.stream.memcpy_htod(&eng_buf[..], &mut scratch.ckpt[0])?;
        {
            let ntok_i = nt as i32;
            let d_i = DIM as i32;
            crate::klaunch!(
                gpu,
                "k_embed_add",
                (nt as u32, 1, 1),
                (256, 1, 1),
                &mut scratch.ckpt[0],
                w,
                &scratch.x_ids,
                &ntok_i,
                &d_i
            );
        }

        // ---- Forward blocks ----
        for l in 0..N_LAYERS {
            block_forward(gpu, w, &offs, scratch, l, b, t)?;
        }

        // ---- Final LayerNorm + fused head (computes dxe and dWte) ----
        op_ln_fwd(
            gpu,
            &mut scratch.ln_b,
            &mut scratch.mean_f,
            &mut scratch.rstd_f,
            &scratch.ckpt[N_LAYERS],
            &offs.lnf_w.view(w),
            &offs.lnf_b.view(w),
            nt,
        );
        head_forward(gpu, w, g, &offs, scratch, y, b, t, ls, grad_a)?;

        // ---- Final LayerNorm backward: dout = grad_a (dxe), dx -> grad_b ----
        op_ln_bwd_params(
            gpu,
            g,
            offs.lnf_w,
            offs.lnf_b,
            grad_a,
            &scratch.ckpt[N_LAYERS],
            &scratch.mean_f,
            &scratch.rstd_f,
            nt,
        );
        op_ln_bwd_dx(
            gpu,
            grad_b,
            grad_a,
            &scratch.ckpt[N_LAYERS],
            &scratch.mean_f,
            &scratch.rstd_f,
            &offs.lnf_w.view(w),
            nt,
            0,
        );

        // ---- Backward blocks ----
        let mut cur_b = true; // incoming gradient currently in grad_b
        for l in (0..N_LAYERS).rev() {
            if cur_b {
                block_backward(gpu, w, g, &offs, scratch, l, grad_b, grad_a, b, t)?;
            } else {
                block_backward(gpu, w, g, &offs, scratch, l, grad_a, grad_b, b, t)?;
            }
            cur_b = !cur_b;
        }
        let embed_grad: &CudaSlice<f32> = if cur_b { grad_b } else { grad_a };

        // ---- Embedding backward (scatter into global wte grad) ----
        {
            let mut gwte = g.slice_mut(0..VOCAB * DIM);
            let ntok_i = nt as i32;
            let d_i = DIM as i32;
            crate::klaunch!(
                gpu,
                "k_embed_bwd",
                (nt as u32, 1, 1),
                (256, 1, 1),
                embed_grad,
                &mut gwte,
                &scratch.x_ids,
                &ntok_i,
                &d_i
            );
        }

        // ---- Engram backward on host ----
        if self.use_engram {
            let dx_host = gpu.stream.clone_dtoh(embed_grad)?;
            for i in 0..nt {
                let row = hi_rows[i];
                let src = &dx_host[i * DIM..(i + 1) * DIM];
                let dst = engram_grads
                    .entry(row)
                    .or_insert_with(|| vec![0f32; DIM]);
                for d in 0..DIM {
                    dst[d] += src[d];
                }
            }
        }

        // Read loss scalar (the D2H above already synchronized this stream).
        let loss_vec = gpu.stream.clone_dtoh(&scratch.loss_val)?;
        let loss_ls = loss_vec[0];
        Ok(loss_ls / ls)
    }

    /// Bytes this client has allocated on the GPU (weights, grads and workspace).
    pub fn reserved_bytes(&self) -> usize {
        let b = self.batch;
        let t = self.seq;
        let nt = self.nt;
        let bh = b * N_HEADS;
        let max_head_rows = b * LOSS_CHUNK.min(t);
        let f = 4usize;
        let mut n = 0usize;
        n += 2 * self.params.offs.total * f; // weights + grads
        n += 2 * nt * DIM * f; // grad_a, grad_b
        n += (N_LAYERS + 1) * nt * DIM * f; // checkpoints
        n += 2 * MAX_SEQ * HEAD_DIM * f; // cos/sin
        n += nt * 4 + max_head_rows * 4; // x_ids, y_chunk
        n += 15 * nt * DIM * f;
        n += 3 * nt * KV_DIM * f;
        n += 6 * nt * f;
        n += 3 * nt * MLP_HIDDEN * f;
        n += 2 * bh * ATTN_QS * t * f;
        n += max_head_rows * VOCAB * f;
        n += 2 * max_head_rows * DIM * f;
        n += 2 * f;
        n
    }

    /// Per-parameter L2 norms of the dense gradient buffer (debug/verification only).
    pub fn grad_norms(&self) -> Result<Vec<(String, f64)>> {
        let g = self.gpu.stream.clone_dtoh(&self.params.g)?;
        let offs = &self.params.offs;
        let mut out: Vec<(String, f64)> = Vec::new();
        let mut add = |name: String, p: P| {
            let s = &g[p.off..p.off + p.len];
            let acc: f64 = s.par_iter().with_min_len(4096).map(|&v| (v as f64) * (v as f64)).sum();
            out.push((name, acc.sqrt()));
        };
        add("wte.weight".into(), offs.wte);
        for (l, b) in offs.blocks.iter().enumerate() {
            for (k, p) in [
                ("ln_1.weight", b.ln1_w),
                ("ln_1.bias", b.ln1_b),
                ("attn.wq.weight", b.wq),
                ("attn.wk.weight", b.wk),
                ("attn.wv.weight", b.wv),
                ("attn.wo.weight", b.wo),
                ("ln_2.weight", b.ln2_w),
                ("ln_2.bias", b.ln2_b),
                ("mlp.w1.weight", b.w1),
                ("mlp.w2.weight", b.w2),
                ("mlp.w3.weight", b.w3),
            ] {
                add(format!("blocks.{l}.{k}"), p);
            }
        }
        add("ln_f.weight".into(), offs.lnf_w);
        add("ln_f.bias".into(), offs.lnf_b);
        Ok(out)
    }

    pub fn window_end(&mut self) -> Result<(f64, f32, bool)> {
        self.window_end_scaled(0, 0)
    }

    /// Optimizer step after a window of micro-steps. When `accum_count < accum_target`,
    /// gradients are rescaled to the mean of the micro-steps actually run (the same
    /// `_rescale_partial_grads` rule as client.py). Pass `accum_count == 0` for no rescale.
    pub fn window_end_scaled(
        &mut self,
        accum_count: usize,
        accum_target: usize,
    ) -> Result<(f64, f32, bool)> {
        let start = std::time::Instant::now();
        let nt = self.nt;
        let _ = nt;
        let total = self.params.offs.total;
        let factor = if accum_count > 0 && accum_count < accum_target {
            accum_target as f32 / accum_count as f32
        } else {
            1.0
        };
        if factor != 1.0 {
            k_scale(&self.gpu, &mut self.params.g, total, factor);
            for gv in self.engram_grads.values_mut() {
                for v in gv.iter_mut() {
                    *v *= factor;
                }
            }
        }
        k_zero(&self.gpu, &mut self.scratch.norm_val, 1);
        {
            let n64 = total as i64;
            let g = &self.params.g;
            let nv = &mut self.scratch.norm_val;
            crate::klaunch!(
                &self.gpu,
                "k_sumsq",
                (grid_for(total), 1, 1),
                (256, 1, 1),
                g,
                &n64,
                nv
            );
        }
        let norm_vec = self.gpu.stream.clone_dtoh(&self.scratch.norm_val)?;
        let norm = norm_vec[0].max(0.0).sqrt();
        let mut finite = norm.is_finite();
        if finite {
            'outer: for gv in self.engram_grads.values() {
                for &v in gv {
                    if !v.is_finite() {
                        finite = false;
                        break 'outer;
                    }
                }
            }
        }
        if finite {
            let coef = (1.0f32 / (norm + 1e-6)).min(1.0);
            if coef < 1.0 {
                k_scale(&self.gpu, &mut self.params.g, total, coef);
            }
            let g_host = self.gpu.stream.clone_dtoh(&self.params.g)?;
            let t = self.opt_t + 1;
            if self.m_host.is_none() {
                self.m_host = Some(vec![0f32; total]);
                self.v_host = Some(vec![0f32; total]);
            }
            let warm_scale = if self.warmup_steps > 0 {
                ((self.opt_t + 1) as f64 / self.warmup_steps as f64).min(1.0) as f32
            } else {
                1.0
            };
            let lr = self.lr * warm_scale;
            let eng_lr = self.eng_lr * warm_scale;
            let emb_beta = self.emb_beta;
            {
                let w_host = &mut self.w_host;
                let m_host = self.m_host.as_mut().unwrap();
                let v_host = self.v_host.as_mut().unwrap();
                // _NonFiniteGuard.step: row mean of wte before the dense step, then
                // _wte_project_step removes (1 - beta) of the step's shared component.
                let wte_len = VOCAB * DIM;
                let m0 = if emb_beta < 1.0 {
                    Some(wte_row_mean(&w_host[..wte_len]))
                } else {
                    None
                };
                dense_adamw_step(w_host, &g_host, m_host, v_host, &self.params.offs, t, lr);
                if let Some(m0) = m0 {
                    wte_project_step(&mut w_host[..wte_len], &m0, emb_beta);
                }
            }
            self.gpu
                .stream
                .memcpy_htod(&self.w_host[..], &mut self.params.w)?;
            let et = self.engram_t + 1;
            engram_step(
                &mut self.engram_table,
                &mut self.engram_grads,
                &mut self.engram_slot,
                &mut self.engram_m,
                &mut self.engram_v,
                et,
                eng_lr,
            );
            self.engram_t = et;
            self.opt_t = t;
        }
        self.engram_grads.clear();
        k_zero(&self.gpu, &mut self.params.g, total);
        self.gpu.sync()?;
        Ok((start.elapsed().as_secs_f64(), norm, finite))
    }
}

fn wte_row_mean(wte: &[f32]) -> Vec<f64> {
    let partial = wte
        .par_chunks(DIM * 256)
        .map(|rows| {
            let mut acc = vec![0f64; DIM];
            for r in rows.chunks_exact(DIM) {
                for d in 0..DIM {
                    acc[d] += r[d] as f64;
                }
            }
            acc
        })
        .reduce(
            || vec![0f64; DIM],
            |mut a, b| {
                for d in 0..DIM {
                    a[d] += b[d];
                }
                a
            },
        );
    let inv = 1.0 / VOCAB as f64;
    partial.into_iter().map(|v| v * inv).collect()
}

fn wte_project_step(wte: &mut [f32], m0: &[f64], beta: f32) {
    let m1 = wte_row_mean(wte);
    let f = (1.0 - beta) as f64;
    let dm: Vec<f32> = (0..DIM).map(|d| ((m1[d] - m0[d]) * f) as f32).collect();
    wte.par_chunks_mut(DIM).for_each(|row| {
        for d in 0..DIM {
            row[d] -= dm[d];
        }
    });
}

fn dense_adamw_step(
    w: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    offs: &ModelOffsets,
    t: u64,
    lr: f32,
) {
    let b1 = BASE_BETA1;
    let b2 = BASE_BETA2;
    let bc1 = 1.0 - b1.powf(t as f32);
    let bc2 = 1.0 - b2.powf(t as f32);
    let step_size = lr / bc1;
    let inv_bc2_sqrt = 1.0 / bc2.sqrt();
    let eps = BASE_EPS;
    let omb1 = 1.0 - b1;
    let omb2 = 1.0 - b2;
    for &(p, wd) in &offs.all {
        let end = p.off + p.len;
        let ws = &mut w[p.off..end];
        let ms = &mut m[p.off..end];
        let vs = &mut v[p.off..end];
        let gs = &g[p.off..end];
        let decay = 1.0 - lr * if wd { BASE_WD } else { 0.0 };
        let update = |ws: &mut [f32], ms: &mut [f32], vs: &mut [f32], gs: &[f32]| {
            for i in 0..ws.len() {
                let gv = gs[i];
                let mv = b1 * ms[i] + omb1 * gv;
                let vv = b2 * vs[i] + omb2 * gv * gv;
                ms[i] = mv;
                vs[i] = vv;
                let denom = vv.sqrt() * inv_bc2_sqrt + eps;
                ws[i] = ws[i] * decay - step_size * (mv / denom);
            }
        };
        const CH: usize = 16384;
        if ws.len() >= CH * 2 {
            ws.par_chunks_mut(CH)
                .zip(ms.par_chunks_mut(CH))
                .zip(vs.par_chunks_mut(CH))
                .zip(gs.par_chunks(CH))
                .for_each(|(((wc, mc), vc), gc)| update(wc, mc, vc, gc));
        } else {
            update(ws, ms, vs, gs);
        }
    }
}

fn engram_step(
    table: &mut [f32],
    grads: &mut HashMap<u32, Vec<f32>>,
    slot_of_row: &mut [i32],
    m_rows: &mut Vec<Vec<f32>>,
    v_rows: &mut Vec<Vec<f32>>,
    t: u64,
    lr_in: f32,
) {
    let bc1 = 1.0 - ENG_BETA1.powf(t as f32);
    let bc2 = 1.0 - ENG_BETA2.powf(t as f32);
    let lr = lr_in / bc1;
    let omb1 = 1.0 - ENG_BETA1;
    let omb2 = 1.0 - ENG_BETA2;
    for (row_u, gvec) in grads.drain() {
        let r = row_u as usize;
        let slot = slot_of_row[r];
        let slot = if slot < 0 {
            let s = m_rows.len() as i32;
            slot_of_row[r] = s;
            m_rows.push(vec![0f32; DIM]);
            v_rows.push(vec![0f32; DIM]);
            s
        } else {
            slot
        } as usize;
        let m = &mut m_rows[slot];
        let v = &mut v_rows[slot];
        let p = &mut table[r * DIM..(r + 1) * DIM];
        for d in 0..DIM {
            let gv = gvec[d];
            let mv = ENG_BETA1 * m[d] + omb1 * gv;
            let vv = ENG_BETA2 * v[d] + omb2 * gv * gv;
            m[d] = mv;
            v[d] = vv;
            let denom = (vv / bc2).sqrt() + ENG_EPS;
            p[d] -= (mv / denom) * lr;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn block_forward(
    gpu: &Gpu,
    w: &CudaSlice<f32>,
    offs: &ModelOffsets,
    scratch: &mut Scratch,
    l: usize,
    b: usize,
    t: usize,
) -> Result<()> {
    let nt = b * t;
    let bo = &offs.blocks[l];
    let Scratch {
        ckpt,
        ln_a,
        mean1,
        rstd1,
        q_rot,
        k_rot,
        k_exp,
        v_exp,
        o,
        o_flat,
        x1,
        ln_b,
        mean2,
        rstd2,
        u1,
        u2,
        z,
        scores,
        t1,
        cos,
        sin,
        ..
    } = scratch;
    let (left, right) = ckpt.split_at_mut(l + 1);
    let h_in: &CudaSlice<f32> = &left[l];
    let h_out: &mut CudaSlice<f32> = &mut right[0];

    op_ln_fwd(
        gpu,
        ln_a,
        mean1,
        rstd1,
        h_in,
        &bo.ln1_w.view(w),
        &bo.ln1_b.view(w),
        nt,
    );

    // q = rope(ln_a @ wq^T)
    gemm::gemm_nt(
        &gpu.blas,
        nt,
        DIM,
        DIM,
        1.0,
        &*ln_a,
        &bo.wq.view(w),
        0.0,
        &mut *t1,
    )?;
    {
        let grid = (nt * N_HEADS) as u32;
        crate::klaunch!(
            gpu,
            "k_rope_fwd",
            (grid, 1, 1),
            (128, 1, 1),
            &mut *q_rot,
            &*t1,
            &*cos,
            &*sin,
            &(b as i32),
            &(t as i32),
            &(N_HEADS as i32),
            &(HEAD_DIM as i32)
        );
    }

    // k = expand(rope(ln_a @ wk^T))
    {
        let mut kproj = t1.slice_mut(0..nt * KV_DIM);
        gemm::gemm_nt(
            &gpu.blas,
            nt,
            KV_DIM,
            DIM,
            1.0,
            &*ln_a,
            &bo.wk.view(w),
            0.0,
            &mut kproj,
        )?;
    }
    {
        let kproj = t1.slice(0..nt * KV_DIM);
        let grid = (nt * N_KV_HEADS) as u32;
        crate::klaunch!(
            gpu,
            "k_rope_fwd",
            (grid, 1, 1),
            (128, 1, 1),
            &mut *k_rot,
            &kproj,
            &*cos,
            &*sin,
            &(b as i32),
            &(t as i32),
            &(N_KV_HEADS as i32),
            &(HEAD_DIM as i32)
        );
    }
    {
        let grid = (nt * N_HEADS) as u32;
        crate::klaunch!(
            gpu,
            "k_kv_expand",
            (grid, 1, 1),
            (128, 1, 1),
            &mut *k_exp,
            &*k_rot,
            &(b as i32),
            &(t as i32),
            &(N_KV_HEADS as i32),
            &(N_HEADS as i32),
            &(HEAD_DIM as i32),
            &(N_REP as i32)
        );
    }

    // v = expand(ln_a @ wv^T)
    {
        let mut vproj = t1.slice_mut(0..nt * KV_DIM);
        gemm::gemm_nt(
            &gpu.blas,
            nt,
            KV_DIM,
            DIM,
            1.0,
            &*ln_a,
            &bo.wv.view(w),
            0.0,
            &mut vproj,
        )?;
    }
    {
        let vproj = t1.slice(0..nt * KV_DIM);
        let grid = (nt * N_HEADS) as u32;
        crate::klaunch!(
            gpu,
            "k_expand_flat",
            (grid, 1, 1),
            (128, 1, 1),
            &mut *v_exp,
            &vproj,
            &(b as i32),
            &(t as i32),
            &(N_KV_HEADS as i32),
            &(N_HEADS as i32),
            &(HEAD_DIM as i32),
            &(N_REP as i32)
        );
    }

    attention_forward(gpu, &*q_rot, &*k_exp, &*v_exp, o, scores, b, t)?;

    {
        let grid = nt as u32;
        crate::klaunch!(
            gpu,
            "k_oh_to_flat",
            (grid, 1, 1),
            (256, 1, 1),
            &mut *o_flat,
            &*o,
            &(b as i32),
            &(t as i32),
            &(N_HEADS as i32),
            &(HEAD_DIM as i32)
        );
    }

    // x1 = h_in + o_flat @ wo^T
    gemm::gemm_nt(
        &gpu.blas,
        nt,
        DIM,
        DIM,
        1.0,
        &*o_flat,
        &bo.wo.view(w),
        0.0,
        &mut *x1,
    )?;
    k_add_inplace(gpu, x1, h_in, nt * DIM);

    // MLP
    op_ln_fwd(
        gpu,
        ln_b,
        mean2,
        rstd2,
        x1,
        &bo.ln2_w.view(w),
        &bo.ln2_b.view(w),
        nt,
    );
    gemm::gemm_nt(
        &gpu.blas,
        nt,
        MLP_HIDDEN,
        DIM,
        1.0,
        &*ln_b,
        &bo.w1.view(w),
        0.0,
        &mut *u1,
    )?;
    gemm::gemm_nt(
        &gpu.blas,
        nt,
        MLP_HIDDEN,
        DIM,
        1.0,
        &*ln_b,
        &bo.w2.view(w),
        0.0,
        &mut *u2,
    )?;
    op_swiglu_fwd(gpu, z, u1, u2, nt * MLP_HIDDEN);
    gemm::gemm_nt(
        &gpu.blas,
        nt,
        DIM,
        MLP_HIDDEN,
        1.0,
        &*z,
        &bo.w3.view(w),
        0.0,
        h_out,
    )?;
    k_add_inplace(gpu, h_out, x1, nt * DIM);
    Ok(())
}

fn attention_forward(
    gpu: &Gpu,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    o: &mut CudaSlice<f32>,
    s: &mut CudaSlice<f32>,
    b: usize,
    t: usize,
) -> Result<()> {
    let bh = b * N_HEADS;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let mut i0 = 0usize;
    while i0 < t {
        let qs = ATTN_QS.min(t - i0);
        let e = (i0 + ATTN_QS).min(t);
        let sz = bh * qs * e;
        let q_len = (bh - 1) * t * HEAD_DIM + qs * HEAD_DIM;
        let kv_len = (bh - 1) * t * HEAD_DIM + e * HEAD_DIM;
        let q_chunk = q.slice(i0 * HEAD_DIM..i0 * HEAD_DIM + q_len);
        let k_pref = k.slice(0..kv_len);
        let v_pref = v.slice(0..kv_len);
        {
            let mut sv = s.slice_mut(0..sz);
            gemm::bgemm_nt(
                &gpu.blas,
                bh,
                qs,
                e,
                HEAD_DIM,
                scale,
                &q_chunk,
                t * HEAD_DIM,
                &k_pref,
                t * HEAD_DIM,
                0.0,
                &mut sv,
                qs * e,
            )?;
            crate::klaunch!(
                gpu,
                "k_softmax_causal",
                ((bh * qs) as u32, 1, 1),
                (256, 1, 1),
                &mut sv,
                &(bh as i32),
                &(qs as i32),
                &(e as i32),
                &(i0 as i32)
            );
        }
        {
            let p = s.slice(0..sz);
            let mut ov = o.slice_mut(i0 * HEAD_DIM..i0 * HEAD_DIM + q_len);
            gemm::bgemm_nn(
                &gpu.blas,
                bh,
                qs,
                HEAD_DIM,
                e,
                1.0,
                &p,
                qs * e,
                &v_pref,
                t * HEAD_DIM,
                0.0,
                &mut ov,
                t * HEAD_DIM,
            )?;
        }
        i0 += ATTN_QS;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attention_backward(
    gpu: &Gpu,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    do_: &CudaSlice<f32>,
    dq: &mut CudaSlice<f32>,
    dk: &mut CudaSlice<f32>,
    dv: &mut CudaSlice<f32>,
    s: &mut CudaSlice<f32>,
    dp: &mut CudaSlice<f32>,
    b: usize,
    t: usize,
) -> Result<()> {
    let bh = b * N_HEADS;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let nt = b * t;
    k_zero(gpu, dq, nt * DIM);
    k_zero(gpu, dk, nt * DIM);
    k_zero(gpu, dv, nt * DIM);
    let mut i0 = 0usize;
    while i0 < t {
        let qs = ATTN_QS.min(t - i0);
        let e = (i0 + ATTN_QS).min(t);
        let sz = bh * qs * e;
        let q_len = (bh - 1) * t * HEAD_DIM + qs * HEAD_DIM;
        let kv_len = (bh - 1) * t * HEAD_DIM + e * HEAD_DIM;
        let q_chunk = q.slice(i0 * HEAD_DIM..i0 * HEAD_DIM + q_len);
        let k_pref = k.slice(0..kv_len);
        let v_pref = v.slice(0..kv_len);
        let do_chunk = do_.slice(i0 * HEAD_DIM..i0 * HEAD_DIM + q_len);

        // P = softmax(scale * Q K^T)
        {
            let mut sv = s.slice_mut(0..sz);
            gemm::bgemm_nt(
                &gpu.blas,
                bh,
                qs,
                e,
                HEAD_DIM,
                scale,
                &q_chunk,
                t * HEAD_DIM,
                &k_pref,
                t * HEAD_DIM,
                0.0,
                &mut sv,
                qs * e,
            )?;
            crate::klaunch!(
                gpu,
                "k_softmax_causal",
                ((bh * qs) as u32, 1, 1),
                (256, 1, 1),
                &mut sv,
                &(bh as i32),
                &(qs as i32),
                &(e as i32),
                &(i0 as i32)
            );
        }
        let p = s.slice(0..sz);

        // dP = dO V^T, then dS = softmax_bwd(dP, P) * scale
        {
            let mut dpv = dp.slice_mut(0..sz);
            gemm::bgemm_nt(
                &gpu.blas,
                bh,
                qs,
                e,
                HEAD_DIM,
                1.0,
                &do_chunk,
                t * HEAD_DIM,
                &v_pref,
                t * HEAD_DIM,
                0.0,
                &mut dpv,
                qs * e,
            )?;
            crate::klaunch!(
                gpu,
                "k_softmax_causal_bwd",
                ((bh * qs) as u32, 1, 1),
                (256, 1, 1),
                &mut dpv,
                &p,
                &(bh as i32),
                &(qs as i32),
                &(e as i32),
                &(i0 as i32),
                &scale
            );
        }
        let ds = dp.slice(0..sz);

        // dQ_chunk = dS K_prefix
        {
            let mut dqv = dq.slice_mut(i0 * HEAD_DIM..i0 * HEAD_DIM + q_len);
            gemm::bgemm_nn(
                &gpu.blas,
                bh,
                qs,
                HEAD_DIM,
                e,
                1.0,
                &ds,
                qs * e,
                &k_pref,
                t * HEAD_DIM,
                0.0,
                &mut dqv,
                t * HEAD_DIM,
            )?;
        }
        // dK_prefix += dS^T Q_chunk
        {
            let mut dkv = dk.slice_mut(0..kv_len);
            gemm::bgemm_tn(
                &gpu.blas,
                bh,
                e,
                HEAD_DIM,
                qs,
                1.0,
                &ds,
                qs * e,
                &q_chunk,
                t * HEAD_DIM,
                1.0,
                &mut dkv,
                t * HEAD_DIM,
            )?;
        }
        // dV_prefix += P^T dO_chunk
        {
            let mut dvv = dv.slice_mut(0..kv_len);
            gemm::bgemm_tn(
                &gpu.blas,
                bh,
                e,
                HEAD_DIM,
                qs,
                1.0,
                &p,
                qs * e,
                &do_chunk,
                t * HEAD_DIM,
                1.0,
                &mut dvv,
                t * HEAD_DIM,
            )?;
        }
        i0 += ATTN_QS;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn head_forward(
    gpu: &Gpu,
    w: &CudaSlice<f32>,
    g: &mut CudaSlice<f32>,
    offs: &ModelOffsets,
    scratch: &mut Scratch,
    y_host: &[i32],
    b: usize,
    t: usize,
    ls: f32,
    dxe: &mut CudaSlice<f32>,
) -> Result<()> {
    let Scratch {
        ln_b,
        logits,
        x_chunk,
        dx_chunk,
        y_chunk,
        loss_val,
        ..
    } = scratch;
    let xe: &CudaSlice<f32> = &*ln_b;
    k_zero(gpu, loss_val, 1);
    let wte = offs.wte.view(w);
    let mut gwte = g.slice_mut(0..VOCAB * DIM);
    let nc = t.div_ceil(LOSS_CHUNK);
    let max_rows = b * LOSS_CHUNK.min(t);
    let mut y_host_chunk = vec![0i32; max_rows];
    let mut t0 = 0usize;
    while t0 < t {
        let len = LOSS_CHUNK.min(t - t0);
        let rows = b * len;
        // _fused_head_pass: each chunk's loss and grads are divided by its own
        // row count n and by nc = ceil(T / loss_chunk).
        let scale = ls / ((rows * nc) as f32);
        crate::klaunch!(
            gpu,
            "k_pack_rows",
            (rows as u32, 1, 1),
            (256, 1, 1),
            &mut *x_chunk,
            xe,
            &(b as i32),
            &(t as i32),
            &(DIM as i32),
            &(t0 as i32),
            &(len as i32)
        );
        for bi in 0..b {
            for i in 0..len {
                y_host_chunk[bi * len + i] = y_host[bi * t + t0 + i];
            }
        }
        {
            let mut yv = y_chunk.slice_mut(0..rows);
            gpu.stream.memcpy_htod(&y_host_chunk[..rows], &mut yv)?;
        }
        {
            let xv = x_chunk.slice(0..rows * DIM);
            let mut logv = logits.slice_mut(0..rows * VOCAB);
            gemm::gemm_nt(
                &gpu.blas,
                rows,
                VOCAB,
                DIM,
                1.0,
                &xv,
                &wte,
                0.0,
                &mut logv,
            )?;
            {
                let rows_i = rows as i32;
                let v_i = VOCAB as i32;
                crate::klaunch!(
                    gpu,
                    "k_ce_grad",
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                    &mut logv,
                    &*y_chunk,
                    &rows_i,
                    &v_i,
                    &scale,
                    &mut *loss_val
                );
            }
            {
                let mut dxv = dx_chunk.slice_mut(0..rows * DIM);
                gemm::gemm_nn(
                    &gpu.blas,
                    rows,
                    DIM,
                    VOCAB,
                    1.0,
                    &logv,
                    &wte,
                    0.0,
                    &mut dxv,
                )?;
            }
            gemm::gemm_tn(
                &gpu.blas,
                VOCAB,
                DIM,
                rows,
                1.0,
                &logv,
                &xv,
                1.0,
                &mut gwte,
            )?;
        }
        {
            let dx_in = dx_chunk.slice(0..rows * DIM);
            crate::klaunch!(
                gpu,
                "k_unpack_rows",
                (rows as u32, 1, 1),
                (256, 1, 1),
                &mut *dxe,
                &dx_in,
                &(b as i32),
                &(t as i32),
                &(DIM as i32),
                &(t0 as i32),
                &(len as i32)
            );
        }
        t0 += LOSS_CHUNK;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn block_backward(
    gpu: &Gpu,
    w: &CudaSlice<f32>,
    g: &mut CudaSlice<f32>,
    offs: &ModelOffsets,
    scratch: &mut Scratch,
    l: usize,
    grad_in: &CudaSlice<f32>,
    grad_out: &mut CudaSlice<f32>,
    b: usize,
    t: usize,
) -> Result<()> {
    let nt = b * t;
    let bo = &offs.blocks[l];
    // Recompute the block forward to repopulate all intermediates.
    block_forward(gpu, w, offs, scratch, l, b, t)?;

    let Scratch {
        ckpt,
        ln_a,
        mean1,
        rstd1,
        q_rot,
        k_exp,
        v_exp,
        o,
        o_flat,
        x1,
        ln_b,
        mean2,
        rstd2,
        u1,
        u2,
        z,
        scores,
        dp,
        dq_rot,
        dk_exp,
        dv_exp,
        dq_flat,
        dk_flat,
        dv_flat,
        t1,
        t2,
        t3,
        cos,
        sin,
        ..
    } = scratch;
    let h_in: &CudaSlice<f32> = &ckpt[l];

    // ---- MLP backward ----
    // dw3 = dm^T z ; dz = dm w3
    {
        let mut gw = bo.w3.view_mut(g);
        gemm::gemm_tn(
            &gpu.blas,
            DIM,
            MLP_HIDDEN,
            nt,
            1.0,
            grad_in,
            z,
            1.0,
            &mut gw,
        )?;
    }
    gemm::gemm_nn(
        &gpu.blas,
        nt,
        MLP_HIDDEN,
        DIM,
        1.0,
        grad_in,
        &bo.w3.view(w),
        0.0,
        &mut *z,
    )?;
    op_swiglu_bwd(gpu, u1, u2, z, nt * MLP_HIDDEN);

    // dw1 = du1^T ln_b ; db = du1 w1
    {
        let mut gw = bo.w1.view_mut(g);
        gemm::gemm_tn(
            &gpu.blas,
            MLP_HIDDEN,
            DIM,
            nt,
            1.0,
            &*u1,
            ln_b,
            1.0,
            &mut gw,
        )?;
    }
    gemm::gemm_nn(
        &gpu.blas,
        nt,
        DIM,
        MLP_HIDDEN,
        1.0,
        &*u1,
        &bo.w1.view(w),
        0.0,
        &mut *t1,
    )?;
    {
        let mut gw = bo.w2.view_mut(g);
        gemm::gemm_tn(
            &gpu.blas,
            MLP_HIDDEN,
            DIM,
            nt,
            1.0,
            &*u2,
            ln_b,
            1.0,
            &mut gw,
        )?;
    }
    gemm::gemm_nn(
        &gpu.blas,
        nt,
        DIM,
        MLP_HIDDEN,
        1.0,
        &*u2,
        &bo.w2.view(w),
        1.0,
        &mut *t1,
    )?;

    // LN2 backward: dgamma/dbeta, dx2 = ln_bwd_dx(t1, x1)
    op_ln_bwd_params(gpu, g, bo.ln2_w, bo.ln2_b, t1, x1, mean2, rstd2, nt);
    op_ln_bwd_dx(gpu, t2, t1, x1, mean2, rstd2, &bo.ln2_w.view(w), nt, 0);
    k_add_inplace(gpu, t2, grad_in, nt * DIM); // t2 = dx1 (total)

    // ---- wo backward ----
    // dwo = dx1^T o_flat ; do_flat = dx1 wo (into ln_b)
    {
        let mut gw = bo.wo.view_mut(g);
        gemm::gemm_tn(
            &gpu.blas,
            DIM,
            DIM,
            nt,
            1.0,
            t2,
            o_flat,
            1.0,
            &mut gw,
        )?;
    }
    gemm::gemm_nn(
        &gpu.blas,
        nt,
        DIM,
        DIM,
        1.0,
        t2,
        &bo.wo.view(w),
        0.0,
        ln_b,
    )?;
    // transpose do_flat (ln_b) -> o holding dO [B,H,T,Dh]
    crate::klaunch!(
        gpu,
        "k_flat_to_oh",
        (nt as u32, 1, 1),
        (256, 1, 1),
        &mut *o,
        &*ln_b,
        &(b as i32),
        &(t as i32),
        &(N_HEADS as i32),
        &(HEAD_DIM as i32)
    );

    // ---- Attention backward ----
    attention_backward(
        gpu,
        q_rot,
        k_exp,
        v_exp,
        o,
        dq_rot,
        dk_exp,
        dv_exp,
        scores,
        dp,
        b,
        t,
    )?;

    // dq_flat = rope_bwd(dq_rot)
    {
        let grid = (nt * N_HEADS) as u32;
        crate::klaunch!(
            gpu,
            "k_rope_bwd_flat",
            (grid, 1, 1),
            (128, 1, 1),
            &mut *dq_flat,
            &*dq_rot,
            &*cos,
            &*sin,
            &(b as i32),
            &(t as i32),
            &(N_HEADS as i32),
            &(HEAD_DIM as i32)
        );
    }
    // dk_flat = reduce_rope_bwd(dk_exp), dv_flat = reduce(dv_exp)
    {
        let grid = (nt * N_KV_HEADS) as u32;
        crate::klaunch!(
            gpu,
            "k_k_reduce_rope_bwd_flat",
            (grid, 1, 1),
            (128, 1, 1),
            &mut *dk_flat,
            &*dk_exp,
            &*cos,
            &*sin,
            &(b as i32),
            &(t as i32),
            &(N_KV_HEADS as i32),
            &(N_HEADS as i32),
            &(HEAD_DIM as i32),
            &(N_REP as i32)
        );
        crate::klaunch!(
            gpu,
            "k_v_reduce_flat",
            (grid, 1, 1),
            (128, 1, 1),
            &mut *dv_flat,
            &*dv_exp,
            &(b as i32),
            &(t as i32),
            &(N_KV_HEADS as i32),
            &(N_HEADS as i32),
            &(HEAD_DIM as i32),
            &(N_REP as i32)
        );
    }

    // ---- q/k/v projection backward ----
    // dwq = dq_flat^T ln_a ; da = dq_flat wq into t3
    {
        let mut gw = bo.wq.view_mut(g);
        gemm::gemm_tn(
            &gpu.blas,
            DIM,
            DIM,
            nt,
            1.0,
            &*dq_flat,
            ln_a,
            1.0,
            &mut gw,
        )?;
    }
    gemm::gemm_nn(
        &gpu.blas,
        nt,
        DIM,
        DIM,
        1.0,
        &*dq_flat,
        &bo.wq.view(w),
        0.0,
        &mut *t3,
    )?;
    // dwk = dk_flat^T ln_a ; da += dk_flat wk
    {
        let mut gw = bo.wk.view_mut(g);
        gemm::gemm_tn(
            &gpu.blas,
            KV_DIM,
            DIM,
            nt,
            1.0,
            &*dk_flat,
            ln_a,
            1.0,
            &mut gw,
        )?;
    }
    gemm::gemm_nn(
        &gpu.blas,
        nt,
        DIM,
        KV_DIM,
        1.0,
        &*dk_flat,
        &bo.wk.view(w),
        1.0,
        &mut *t3,
    )?;
    // dwv = dv_flat^T ln_a ; da += dv_flat wv
    {
        let mut gw = bo.wv.view_mut(g);
        gemm::gemm_tn(
            &gpu.blas,
            KV_DIM,
            DIM,
            nt,
            1.0,
            &*dv_flat,
            ln_a,
            1.0,
            &mut gw,
        )?;
    }
    gemm::gemm_nn(
        &gpu.blas,
        nt,
        DIM,
        KV_DIM,
        1.0,
        &*dv_flat,
        &bo.wv.view(w),
        1.0,
        &mut *t3,
    )?;

    // LN1 backward params and dx
    op_ln_bwd_params(gpu, g, bo.ln1_w, bo.ln1_b, t3, h_in, mean1, rstd1, nt);
    k_copy(gpu, grad_out, t2, nt * DIM);
    op_ln_bwd_dx(gpu, grad_out, t3, h_in, mean1, rstd1, &bo.ln1_w.view(w), nt, 1);
    Ok(())
}
