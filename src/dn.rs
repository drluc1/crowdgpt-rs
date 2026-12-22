//! Gated DeltaNet (Crowd-v1.7) chunkwise forward/backward, streamed per chunk
//! so memory stays O(B*NH*CS*HD + B*NH*HD*HD), not O(nchunk).

use anyhow::Result;

use crate::backend::{Arg, Buf, Device};
use crate::v17::V17Config;
use crate::v17_engine::*;

#[allow(non_snake_case)]
pub struct DnScratch {
    pub b: usize,
    pub nh: usize,
    pub t: usize,
    pub hd: usize,
    pub cs: usize,
    pub nchunk: usize,
    pub bh: usize,
    pub nt_h: usize,
    pub nt_hh: usize,
    // token-level persistent [B,NH,T,HD]
    pub qn: Buf,
    pub kn: Buf,
    pub v: Buf,
    pub g_raw: Buf,
    pub o_raw: Buf,
    pub gout: Buf,
    pub o_norm_val: Buf,
    pub o_rstd: Buf,
    pub qnorm: Buf,
    /// Raw (pre-L2-norm) head-major q and k, needed by the L2-norm backward.
    pub q_raw: Buf,
    pub k_raw: Buf,
    pub knorm: Buf,
    pub alpha_raw: Buf, // flat [B*T, NH]
    pub beta_raw: Buf,
    // chunk-level
    pub q: Buf,
    pub k: Buf,
    pub vc: Buf,
    pub la: Buf,
    pub bt: Buf,
    pub gcum: Buf,
    pub decs: Buf,
    pub decc: Buf,
    pub flag: Buf,
    pub kk: Buf,
    pub a: Buf,
    pub ainv: Buf,
    pub rhsw: Buf,
    pub rhsu: Buf,
    pub wm: Buf,
    pub um: Buf,
    pub uadj: Buf,
    pub qkc: Buf,
    pub qs: Buf,
    pub kdec: Buf,
    pub cdec: Buf,
    pub states: Buf, // [(nchunk+1), BH, HD, HD]
    // backward chunk temps
    pub dS: Buf,
    pub dO: Buf,
    pub duadj: Buf,
    pub dqkc: Buf,
    pub dqs: Buf,
    pub dW: Buf,
    pub dU: Buf,
    pub dAinv: Buf,
    pub dA: Buf,
    pub dkk: Buf,
    pub drhsw: Buf,
    pub drhsu: Buf,
    pub dq_c: Buf,
    pub dk_c: Buf,
    pub dv_c: Buf,
    pub tmp_v1: Buf,
    pub tmp_st: Buf,
    pub tmp_st2: Buf,
    pub tmp_m1: Buf,
    pub tmp_m2: Buf,
    pub kd_exp: Buf,
    pub kd_flag: Buf,
    pub cdec_grad: Buf,
    // token-level gradients
    pub dq_hm: Buf,
    pub dk_hm: Buf,
    pub dv_hm: Buf,
    pub dg_hm: Buf,
    pub d_out: Buf,
    pub dout_eff: Buf,
    pub d_oraw: Buf,
    pub la_tok: Buf,
    pub bt_tok: Buf,
}

impl DnScratch {
    pub fn new(dev: &Device, cfg: &V17Config, b: usize, t: usize) -> Result<Self> {
        let nh = cfg.n_heads;
        let hd = cfg.head_dim;
        let cs = cfg.deltanet_chunk.min(t.max(1)).max(16);
        let nchunk = t.div_ceil(cs);
        let bh = b * nh;
        let nt_h = bh * t * hd;
        let nt_hh = b * t * nh;
        let cv = bh * cs * hd;
        let cm = bh * cs * cs;
        let rows = bh * cs;
        let st = bh * hd * hd;
        Ok(Self {
            b,
            nh,
            t,
            hd,
            cs,
            nchunk,
            bh,
            nt_h,
            nt_hh,
            qn: dev.alloc(nt_h)?,
            kn: dev.alloc(nt_h)?,
            v: dev.alloc(nt_h)?,
            g_raw: dev.alloc(nt_h)?,
            o_raw: dev.alloc(nt_h)?,
            gout: dev.alloc(nt_h)?,
            o_norm_val: dev.alloc(nt_h)?,
            o_rstd: dev.alloc(bh * t)?,
            qnorm: dev.alloc(bh * t)?,
            q_raw: dev.alloc(nt_h)?,
            k_raw: dev.alloc(nt_h)?,
            knorm: dev.alloc(bh * t)?,
            alpha_raw: dev.alloc(nt_hh)?,
            beta_raw: dev.alloc(nt_hh)?,
            q: dev.alloc(cv)?,
            k: dev.alloc(cv)?,
            vc: dev.alloc(cv)?,
            la: dev.alloc(rows)?,
            bt: dev.alloc(rows)?,
            gcum: dev.alloc(rows)?,
            decs: dev.alloc(cm)?,
            decc: dev.alloc(cm)?,
            flag: dev.alloc(cm)?,
            kk: dev.alloc(cm)?,
            a: dev.alloc(cm)?,
            ainv: dev.alloc(cm)?,
            rhsw: dev.alloc(cv)?,
            rhsu: dev.alloc(cv)?,
            wm: dev.alloc(cv)?,
            um: dev.alloc(cv)?,
            uadj: dev.alloc(cv)?,
            qkc: dev.alloc(cm)?,
            qs: dev.alloc(cv)?,
            kdec: dev.alloc(cv)?,
            cdec: dev.alloc(bh)?,
            states: dev.alloc(st * (nchunk + 1))?,
            dS: dev.alloc(st)?,
            dO: dev.alloc(cv)?,
            duadj: dev.alloc(cv)?,
            dqkc: dev.alloc(cm)?,
            dqs: dev.alloc(cv)?,
            dW: dev.alloc(cv)?,
            dU: dev.alloc(cv)?,
            dAinv: dev.alloc(cm)?,
            dA: dev.alloc(cm)?,
            dkk: dev.alloc(cm)?,
            drhsw: dev.alloc(cv)?,
            drhsu: dev.alloc(cv)?,
            dq_c: dev.alloc(cv)?,
            dk_c: dev.alloc(cv)?,
            dv_c: dev.alloc(cv)?,
            tmp_v1: dev.alloc(cv)?,
            tmp_st: dev.alloc(st)?,
            tmp_st2: dev.alloc(st)?,
            tmp_m1: dev.alloc(cm)?,
            tmp_m2: dev.alloc(cm)?,
            kd_exp: dev.alloc(rows)?,
            kd_flag: dev.alloc(rows)?,
            cdec_grad: dev.alloc(bh)?,
            dq_hm: dev.alloc(nt_h)?,
            dk_hm: dev.alloc(nt_h)?,
            dv_hm: dev.alloc(nt_h)?,
            dg_hm: dev.alloc(nt_h)?,
            d_out: dev.alloc(nt_h)?,
            dout_eff: dev.alloc(nt_h)?,
            d_oraw: dev.alloc(nt_h)?,
            la_tok: dev.alloc(bh * t)?,
            bt_tok: dev.alloc(bh * t)?,
        })
    }
    fn cv(&self) -> usize {
        self.bh * self.cs * self.hd
    }
    fn cm(&self) -> usize {
        self.bh * self.cs * self.cs
    }
    fn rows(&self) -> usize {
        self.bh * self.cs
    }
    fn st(&self) -> usize {
        self.bh * self.hd * self.hd
    }
}

fn pack_hd(dev: &Device, s: &DnScratch, c: usize, dst: &Buf, src: &Buf) -> Result<()> {
    dev.launch(
        "k_dn_pack_chunk_hd",
        ((s.bh * s.cs) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(dst),
            Arg::buf(src),
            i32a(c as i32),
            i32a(s.b as i32),
            i32a(s.nh as i32),
            i32a(s.t as i32),
            i32a(s.hd as i32),
            i32a(s.cs as i32),
        ],
    )
}
fn pack_s(dev: &Device, s: &DnScratch, c: usize, dst: &Buf, src: &Buf) -> Result<()> {
    dev.launch(
        "k_dn_pack_chunk_s",
        ((s.bh * s.cs) as u32, 1, 1),
        (32, 1, 1),
        &[
            Arg::buf(dst),
            Arg::buf(src),
            i32a(c as i32),
            i32a(s.b as i32),
            i32a(s.nh as i32),
            i32a(s.t as i32),
            i32a(s.cs as i32),
        ],
    )
}
fn scatter_add_hd(dev: &Device, s: &DnScratch, c: usize, dst: &Buf, src: &Buf) -> Result<()> {
    dev.launch(
        "k_dn_scatter_chunk_hd_add",
        ((s.bh * s.cs) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(dst),
            Arg::buf(src),
            i32a(c as i32),
            i32a(s.b as i32),
            i32a(s.nh as i32),
            i32a(s.t as i32),
            i32a(s.hd as i32),
            i32a(s.cs as i32),
        ],
    )
}
fn unpack_hd(dev: &Device, s: &DnScratch, c: usize, dst: &Buf, src: &Buf) -> Result<()> {
    dev.launch(
        "k_dn_unpack_chunk_hd",
        ((s.bh * s.cs) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(dst),
            Arg::buf(src),
            i32a(c as i32),
            i32a(s.b as i32),
            i32a(s.nh as i32),
            i32a(s.t as i32),
            i32a(s.hd as i32),
            i32a(s.cs as i32),
        ],
    )
}
fn unpack_s_add(dev: &Device, s: &DnScratch, c: usize, dst: &Buf, src: &Buf, accum: bool) -> Result<()> {
    dev.launch(
        "k_dn_unpack_s_add",
        ((s.bh * s.cs) as u32, 1, 1),
        (32, 1, 1),
        &[
            Arg::buf(dst),
            Arg::buf(src),
            i32a(c as i32),
            i32a(s.b as i32),
            i32a(s.nh as i32),
            i32a(s.t as i32),
            i32a(s.cs as i32),
            i32a(accum as i32),
        ],
    )
}

fn bt_to_bht(dev: &Device, dst: &Buf, src: &Buf, b: usize, t: usize, nh: usize) -> Result<()> {
    let total = b * t * nh;
    dev.launch(
        "k_bt_to_bht",
        (grid_for(total), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(dst),
            Arg::buf(src),
            i32a(b as i32),
            i32a(t as i32),
            i32a(nh as i32),
        ],
    )
}
fn bht_to_bt(
    dev: &Device, dst: &Buf, src: &Buf, b: usize, t: usize, nh: usize, rnd: bool,
) -> Result<()> {
    let total = b * t * nh;
    dev.launch(
        "k_bht_to_bt",
        (grid_for(total), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(dst),
            Arg::buf(src),
            i32a(b as i32),
            i32a(t as i32),
            i32a(nh as i32),
            i32a(0),
            i32a(rnd as i32),
        ],
    )
}

/// Compute token-level `la_tok` (`logsigmoid(alpha).clamp(-8)`) and `bt_tok`
/// (`sigmoid(beta)`) in `[B,NH,T]` layout.
fn preprocess_alpha_beta(dev: &Device, s: &mut DnScratch) -> Result<()> {
    let tmp = dev.alloc(s.nt_hh)?;
    dev.launch(
        "k_logsigmoid_clamp8",
        (grid_for(s.nt_hh), 1, 1),
        (256, 1, 1),
        &[Arg::buf(&tmp), Arg::buf(&s.alpha_raw), Arg::I64(s.nt_hh as i64)],
    )?;
    bt_to_bht(dev, &s.la_tok, &tmp, s.b, s.t, s.nh)?;
    k_sigmoid_fwd(dev, &tmp, &s.beta_raw, s.nt_hh, false)?;
    bt_to_bht(dev, &s.bt_tok, &tmp, s.b, s.t, s.nh)?;
    Ok(())
}

/// Run the per-chunk forward transform for chunk `c` given `state_before`.
/// Fills `q,k,vc,la,bt,gcum,decs,decc,flag,kk,a,ainv,rhsw,rhsu,wm,um,uadj,
/// qkc,qs,kdec,cdec` and writes output chunk into `o_raw` + `state_next`.
fn chunk_forward(
    dev: &Device, s: &mut DnScratch, c: usize, state_before: &Buf, state_next: &Buf,
) -> Result<()> {
    let bh = s.bh;
    let hd = s.hd;
    let cs = s.cs;
    let cv = s.cv();
    let cm = s.cm();
    let st = s.st();
    pack_hd(dev, s, c, &s.q, &s.qn)?;
    pack_hd(dev, s, c, &s.k, &s.kn)?;
    pack_hd(dev, s, c, &s.vc, &s.v)?;
    pack_s(dev, s, c, &s.la, &s.la_tok)?;
    pack_s(dev, s, c, &s.bt, &s.bt_tok)?;
    dev.launch(
        "k_dn_cumsum",
        (bh as u32, 1, 1),
        (32, 1, 1),
        &[
            Arg::buf(&s.gcum),
            Arg::buf(&s.la),
            i32a(bh as i32),
            i32a(cs as i32),
        ],
    )?;
    dev.launch(
        "k_dn_decay",
        (grid_for(cm), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(&s.decs),
            Arg::buf(&s.decc),
            Arg::buf(&s.flag),
            Arg::buf(&s.gcum),
            i32a(bh as i32),
            i32a(cs as i32),
        ],
    )?;
    bgemm_nt(dev, bh, cs, cs, hd, 1.0, &s.k, cs * hd, &s.k, cs * hd, 0.0, &s.kk, cs * cs)?;
    dev.launch(
        "k_dn_build_a",
        (grid_for(cm), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(&s.a),
            Arg::buf(&s.kk),
            Arg::buf(&s.decs),
            Arg::buf(&s.bt),
            i32a(bh as i32),
            i32a(cs as i32),
        ],
    )?;
    k_unit_lower_inv(dev, &s.ainv, &s.a, bh, cs)?;
    dev.launch(
        "k_dn_rhs",
        (grid_for(cv), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(&s.rhsw),
            Arg::buf(&s.rhsu),
            Arg::buf(&s.k),
            Arg::buf(&s.vc),
            Arg::buf(&s.gcum),
            Arg::buf(&s.bt),
            i32a(bh as i32),
            i32a(cs as i32),
            i32a(hd as i32),
        ],
    )?;
    bgemm_nn(dev, bh, cs, hd, cs, 1.0, &s.ainv, cs * cs, &s.rhsw, cs * hd, 0.0, &s.wm, cs * hd)?;
    bgemm_nn(dev, bh, cs, hd, cs, 1.0, &s.ainv, cs * cs, &s.rhsu, cs * hd, 0.0, &s.um, cs * hd)?;
    bgemm_nn(dev, bh, cs, hd, hd, 1.0, &s.wm, cs * hd, state_before, hd * hd, 0.0, &s.tmp_st, cs * hd)?;
    dev.launch(
        "k_dn_sub",
        (grid_for(cv), 1, 1),
        (256, 1, 1),
        &[Arg::buf(&s.uadj), Arg::buf(&s.um), Arg::buf(&s.tmp_st), Arg::I64(cv as i64)],
    )?;
    dev.launch(
        "k_dn_scale_rows",
        (grid_for(cv), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(&s.qs),
            Arg::buf(&s.q),
            Arg::buf(&s.gcum),
            i32a(bh as i32),
            i32a(cs as i32),
            i32a(hd as i32),
        ],
    )?;
    bgemm_nt(dev, bh, cs, cs, hd, 1.0, &s.q, cs * hd, &s.k, cs * hd, 0.0, &s.qkc, cs * cs)?;
    dev.launch(
        "k_dn_mul_decay_mat",
        (grid_for(cm), 1, 1),
        (256, 1, 1),
        &[Arg::buf(&s.qkc), Arg::buf(&s.decc), Arg::I64(cm as i64)],
    )?;
    dev.launch(
        "k_dn_kdecay",
        (grid_for(cv), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(&s.kdec),
            Arg::buf(&s.k),
            Arg::buf(&s.gcum),
            Arg::buf(&s.cdec),
            i32a(bh as i32),
            i32a(cs as i32),
            i32a(hd as i32),
        ],
    )?;
    dev.launch(
        "k_dn_chunk_decay",
        (bh as u32, 1, 1),
        (32, 1, 1),
        &[Arg::buf(&s.cdec), Arg::buf(&s.gcum), i32a(bh as i32), i32a(cs as i32)],
    )?;
    bgemm_nn(dev, bh, cs, hd, hd, 1.0, &s.qs, cs * hd, state_before, hd * hd, 0.0, &s.tmp_v1, cs * hd)?;
    bgemm_nn(dev, bh, cs, hd, cs, 1.0, &s.qkc, cs * cs, &s.uadj, cs * hd, 1.0, &s.tmp_v1, cs * hd)?;
    unpack_hd(dev, s, c, &s.o_raw, &s.tmp_v1)?;
    bgemm_tn(dev, bh, hd, hd, cs, 1.0, &s.kdec, cs * hd, &s.uadj, cs * hd, 0.0, &s.tmp_st, hd * hd)?;
    dev.launch(
        "k_dn_state_update",
        (grid_for(st), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(state_next),
            Arg::buf(&s.tmp_st),
            Arg::buf(state_before),
            Arg::buf(&s.cdec),
            i32a(bh as i32),
            i32a((hd * hd) as i32),
        ],
    )?;
    Ok(())
}

/// "nee (Crowd-v1.7) chunkwise forward. `q_flat`, `k_flat`, `v_flat`, `g_flat`
/// are `[B*T, NH*HD]`; `alpha_flat`, `beta_flat` are `[B*T, NH]` raw outputs.
/// Writes the module output (o_norm(out) * silu(g), rounded in bf16 mode) into
/// `out_flat` (`[B*T, NH*HD]`).
#[allow(clippy::too_many_arguments)]
pub fn dn_forward(
    dev: &Device,
    s: &mut DnScratch,
    cfg: &V17Config,
    q_flat: &Buf,
    k_flat: &Buf,
    v_flat: &Buf,
    g_flat: &Buf,
    alpha_flat: &Buf,
    beta_flat: &Buf,
    o_norm_w: &Buf,
    out_flat: &Buf,
    tmp_hm: &Buf,
    bf16: bool,
) -> Result<()> {
    let rows_hd = s.bh * s.t;
    let _ = tmp_hm;
    flat_to_heads(dev, &s.q_raw, q_flat, s.b, s.t, s.nh, s.hd)?;
    k_l2norm_fwd(dev, &s.qn, &s.qnorm, &s.q_raw, rows_hd, s.hd)?;
    flat_to_heads(dev, &s.k_raw, k_flat, s.b, s.t, s.nh, s.hd)?;
    k_l2norm_fwd(dev, &s.kn, &s.knorm, &s.k_raw, rows_hd, s.hd)?;
    flat_to_heads(dev, &s.v, v_flat, s.b, s.t, s.nh, s.hd)?;
    flat_to_heads(dev, &s.g_raw, g_flat, s.b, s.t, s.nh, s.hd)?;
    k_copy(dev, &s.alpha_raw, alpha_flat, s.nt_hh)?;
    k_copy(dev, &s.beta_raw, beta_flat, s.nt_hh)?;
    k_silu_fwd(dev, &s.gout, &s.g_raw, s.nt_h, bf16)?;
    preprocess_alpha_beta(dev, s)?;

    let st = s.st();
    k_zero(dev, &s.states.slice(0..st), st)?;
    for c in 0..s.nchunk {
        let sb = s.states.slice(c * st..(c + 1) * st);
        let sn = s.states.slice((c + 1) * st..(c + 2) * st);
        chunk_forward(dev, s, c, &sb, &sn)?;
    }
    k_rmsnorm_fwd(
        dev, &s.o_norm_val, &s.o_rstd, &s.o_raw, o_norm_w, None, s.bh * s.t, s.hd, cfg.rms_eps,
        0,
    )?;
    let val = dev.alloc(s.nt_h)?;
    k_mul_out(dev, &val, &s.o_norm_val, &s.gout, s.nt_h)?;
    heads_to_flat(dev, out_flat, &val, s.b, s.t, s.nh, s.hd, bf16)?;
    Ok(())
}

/// Backward of DeltaNet. `d_out_flat` is `[B*T, NH*HD]`; writes flat gradients
/// `dq_flat`, `dk_flat`, `dv_flat`, `dg_flat` (`[B*T, NH*HD]`), `d_alpha_flat`,
/// `d_beta_flat` (`[B*T, NH]`) and accumulates `o_norm_w` gradient into
/// `d_onorm_w`.
#[allow(clippy::too_many_arguments)]
pub fn dn_backward(
    dev: &Device,
    s: &mut DnScratch,
    cfg: &V17Config,
    d_out_flat: &Buf,
    o_norm_w: &Buf,
    dq_flat: &Buf,
    dk_flat: &Buf,
    dv_flat: &Buf,
    dg_flat: &Buf,
    d_alpha_flat: &Buf,
    d_beta_flat: &Buf,
    d_onorm_w: &Buf,
    bf16: bool,
) -> Result<()> {
    let bh = s.bh;
    let nh = s.nh;
    let hd = s.hd;
    let cs = s.cs;
    let cv = s.cv();
    let cm = s.cm();
    let rows = s.rows();
    let st = s.st();
    let nt_h = s.nt_h;
    let nt_hh = s.nt_hh;

    // ---- 1) token-level o_norm + g_out backward ----
    // Recompute o_norm_val = o_norm(o_raw) (fp32), rounded g_out already recomputed/cached.
    k_rmsnorm_fwd(
        dev, &s.o_norm_val, &s.o_rstd, &s.o_raw, o_norm_w, None, bh * s.t, hd, cfg.rms_eps, 0,
    )?;
    flat_to_heads(dev, &s.d_out, d_out_flat, s.b, s.t, nh, hd)?;
    if bf16 {
        k_copy_round(dev, &s.dout_eff, &s.d_out, nt_h)?;
    } else {
        k_copy(dev, &s.dout_eff, &s.d_out, nt_h)?;
    }
    k_mul_out(dev, &s.dq_hm, &s.dout_eff, &s.gout, nt_h)?; // d_o_norm_val
    k_mul_out(dev, &s.dk_hm, &s.dout_eff, &s.o_norm_val, nt_h)?; // d_g_out
    // d_o_raw = rmsnorm_bwd_dx(o_norm_val); also d_o_norm_w
    k_rmsnorm_bwd_dx(
        dev, &s.d_oraw, &s.dq_hm, &s.o_raw, &s.o_rstd, o_norm_w, None, bh * s.t, hd, false, false,
    )?;
    k_rmsnorm_bwd_w(
        dev, d_onorm_w, None, &s.dq_hm, &s.o_raw, &s.o_rstd, o_norm_w, None, bh * s.t, hd,
    )?;
    // d_g_raw (silu backward) -> head-major s.dg_hm
    dev.launch(
        "k_silu_bwd",
        (grid_for(nt_h), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(&s.dg_hm),
            Arg::buf(&s.g_raw),
            Arg::buf(&s.dk_hm),
            Arg::I64(nt_h as i64),
            i32a(bf16 as i32),
        ],
    )?;

    // ---- 2) chunk recurrence backward ----
    // Prepare token grads as head-major accumulators.
    k_zero(dev, &s.dq_hm, nt_h)?;
    k_zero(dev, &s.dk_hm, nt_h)?;
    k_zero(dev, &s.dv_hm, nt_h)?;
    let d_la_tok = dev.alloc(bh * s.t)?;
    let d_bt_tok = dev.alloc(bh * s.t)?;
    k_zero(dev, &d_la_tok, bh * s.t)?;
    k_zero(dev, &d_bt_tok, bh * s.t)?;
    k_zero(dev, &s.dS, st)?;

    // per-chunk dgcum and dbeta buffers in chunk layout ([rows])
    let dgcum_chunk = dev.alloc(rows)?;
    let dbt_chunk = dev.alloc(rows)?;
    k_zero(dev, &dgcum_chunk, rows)?;
    k_zero(dev, &dbt_chunk, rows)?;
    let dkdec_chunks = dev.alloc(cv * s.nchunk)?;
    k_zero(dev, &dkdec_chunks, cv * s.nchunk)?;

    for c in (0..s.nchunk).rev() {
        // g_cum is a per-chunk cumsum: its gradient is built and consumed
        // within this iteration, so the chunk-local buffers start at zero.
        k_zero(dev, &dgcum_chunk, rows)?;
        k_zero(dev, &dbt_chunk, rows)?;
        let state_before = s.states.slice(c * st..(c + 1) * st);
        let tmp_st2 = s.tmp_st2.slice(0..st);
        // Recompute forward chunk intermediates.
        chunk_forward(dev, s, c, &state_before, &tmp_st2)?;
        // dO_chunk from d_oraw (head-major).
        pack_hd(dev, s, c, &s.dO, &s.d_oraw)?;
        // u_adj = U - W @ state_before (chunk_forward already computed s.uadj)
        // du_adj = qkc^T @ dO + kdec @ dS
        bgemm_tn(dev, bh, cs, hd, cs, 1.0, &s.qkc, cs * cs, &s.dO, cs * hd, 0.0, &s.duadj, cs * hd)?;
        bgemm_nn(dev, bh, cs, hd, hd, 1.0, &s.kdec, cs * hd, &s.dS, hd * hd, 1.0, &s.duadj, cs * hd)?;
        // d_qkc = dO @ u_adj^T
        bgemm_nt(dev, bh, cs, cs, hd, 1.0, &s.dO, cs * hd, &s.uadj, cs * hd, 0.0, &s.dqkc, cs * cs)?;
        // d_qs = dO @ state_before^T
        bgemm_nt(dev, bh, cs, hd, hd, 1.0, &s.dO, cs * hd, &state_before, hd * hd, 0.0, &s.dqs, cs * hd)?;
        // dW = - du_adj @ state_before^T ; dU = du_adj
        bgemm_nt(dev, bh, cs, hd, hd, -1.0, &s.duadj, cs * hd, &state_before, hd * hd, 0.0, &s.dW, cs * hd)?;
        k_copy(dev, &s.dU, &s.duadj, cv)?;
        // d_kdec = u_adj @ dS^T -> dkdec_chunks[c]
        let dkdec_c = dkdec_chunks.slice(c * cv..(c + 1) * cv);
        bgemm_nt(dev, bh, cs, hd, hd, 1.0, &s.uadj, cs * hd, &s.dS, hd * hd, 0.0, &dkdec_c, cs * hd)?;
        // chunk_decay grad: dG_last += cdec * sum(dS * state_before)
        dev.launch(
            "k_dn_cdec_dot",
            (bh as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&s.cdec_grad),
                Arg::buf(&s.dS),
                Arg::buf(&state_before),
                i32a(bh as i32),
                i32a((hd * hd) as i32),
            ],
        )?;
        dev.launch(
            "k_mul_inplace",
            (grid_for(bh), 1, 1),
            (256, 1, 1),
            &[Arg::buf(&s.cdec_grad), Arg::buf(&s.cdec), Arg::I64(bh as i64)],
        )?;
        dev.launch(
            "k_dn_add_last",
            (bh as u32, 1, 1),
            (32, 1, 1),
            &[
                Arg::buf(&dgcum_chunk),
                Arg::buf(&s.cdec_grad),
                i32a(0),
                i32a(s.nchunk as i32),
                i32a(bh as i32),
                i32a(cs as i32),
            ],
        )?;

        // dq_c/dk_c from qkc matmul
        dev.launch(
            "k_dn_mul",
            (grid_for(cm), 1, 1),
            (256, 1, 1),
            &[Arg::buf(&s.tmp_m1), Arg::buf(&s.dqkc), Arg::buf(&s.decc), Arg::I64(cm as i64)],
        )?;
        k_zero(dev, &s.dq_c, cv)?;
        k_zero(dev, &s.dk_c, cv)?;
        bgemm_nn(dev, bh, cs, hd, cs, 1.0, &s.tmp_m1, cs * cs, &s.k, cs * hd, 0.0, &s.dq_c, cs * hd)?;
        bgemm_tn(dev, bh, cs, hd, cs, 1.0, &s.tmp_m1, cs * cs, &s.q, cs * hd, 0.0, &s.dk_c, cs * hd)?;
        // dgcum from qkc decay: mult = raw q@k^T
        bgemm_nt(dev, bh, cs, cs, hd, 1.0, &s.q, cs * hd, &s.k, cs * hd, 0.0, &s.tmp_m2, cs * cs)?;
        dev.launch(
            "k_dn_gdiff_nonstrict_grad",
            (bh as u32, 1, 1),
            (64, 1, 1),
            &[
                Arg::buf(&dgcum_chunk.clone()),
                Arg::buf(&s.dqkc),
                Arg::buf(&s.tmp_m2),
                Arg::buf(&s.decc),
                Arg::buf(&s.flag),
                i32a(bh as i32),
                i32a(cs as i32),
            ],
        )?;
        // dqs -> dq and dgcum
        bgemm_nt(dev, bh, cs, cs, hd, 1.0, &s.q, cs * hd, &s.k, cs * hd, 0.0, &s.tmp_m2, cs * cs)?;
        dev.launch(
            "k_dn_qscaled_grad",
            (bh as u32, 1, 1),
            (64, 1, 1),
            &[
                Arg::buf(&s.dq_c),
                Arg::buf(&dgcum_chunk.clone()),
                Arg::buf(&s.dqs),
                Arg::buf(&s.q),
                Arg::buf(&s.gcum),
                i32a(bh as i32),
                i32a(cs as i32),
                i32a(hd as i32),
            ],
        )?;

        // A/rhs grads
        bgemm_tn(dev, bh, cs, hd, cs, 1.0, &s.ainv, cs * cs, &s.dW, cs * hd, 0.0, &s.drhsw, cs * hd)?;
        bgemm_tn(dev, bh, cs, hd, cs, 1.0, &s.ainv, cs * cs, &s.dU, cs * hd, 0.0, &s.drhsu, cs * hd)?;
        bgemm_nt(dev, bh, cs, cs, hd, 1.0, &s.dW, cs * hd, &s.rhsw, cs * hd, 0.0, &s.dAinv, cs * cs)?;
        bgemm_nt(dev, bh, cs, cs, hd, 1.0, &s.dU, cs * hd, &s.rhsu, cs * hd, 1.0, &s.dAinv, cs * cs)?;
        // d(A^-1) -> dA = -A^-T @ d(A^-1) @ A^-T
        bgemm_tn(dev, bh, cs, cs, cs, 1.0, &s.ainv, cs * cs, &s.dAinv, cs * cs, 0.0, &s.tmp_m1, cs * cs)?;
        bgemm_nt(dev, bh, cs, cs, cs, -1.0, &s.tmp_m1, cs * cs, &s.ainv, cs * cs, 0.0, &s.dA, cs * cs)?;
        dev.launch(
            "k_dn_mask_mat",
            (grid_for(cm), 1, 1),
            (256, 1, 1),
            &[Arg::buf(&s.dA), i32a(bh as i32), i32a(cs as i32), i32a(1)],
        )?;
        dev.launch(
            "k_dn_a_decay_grad",
            (bh as u32, 1, 1),
            (64, 1, 1),
            &[
                Arg::buf(&dgcum_chunk.clone()),
                Arg::buf(&dbt_chunk.clone()),
                Arg::buf(&s.dkk),
                Arg::buf(&s.dA),
                Arg::buf(&s.bt),
                Arg::buf(&s.kk),
                Arg::buf(&s.decs),
                Arg::buf(&s.flag),
                i32a(bh as i32),
                i32a(cs as i32),
            ],
        )?;
        // dk from kk
        bgemm_nn(dev, bh, cs, hd, cs, 1.0, &s.dkk, cs * cs, &s.k, cs * hd, 1.0, &s.dk_c, cs * hd)?;
        bgemm_tn(dev, bh, cs, hd, cs, 1.0, &s.dkk, cs * cs, &s.k, cs * hd, 1.0, &s.dk_c, cs * hd)?;
        // rhs grads: dk, dv, dbeta, dgcum
        k_zero(dev, &s.dv_c, cv)?;
        dev.launch(
            "k_dn_rhs_bwd",
            (bh as u32, 1, 1),
            (64, 1, 1),
            &[
                Arg::buf(&s.dk_c),
                Arg::buf(&s.dv_c),
                Arg::buf(&dbt_chunk.clone()),
                Arg::buf(&dgcum_chunk.clone()),
                Arg::buf(&s.drhsw),
                Arg::buf(&s.drhsu),
                Arg::buf(&s.k),
                Arg::buf(&s.vc),
                Arg::buf(&s.gcum),
                Arg::buf(&s.bt),
                i32a(bh as i32),
                i32a(cs as i32),
                i32a(hd as i32),
            ],
        )?;
        // kdec grads: factors kd_exp/kd_flag per chunk and beta/gcum via gend.
        dev.launch(
            "k_dn_kd_ef",
            (bh as u32, 1, 1),
            (32, 1, 1),
            &[
                Arg::buf(&s.kd_exp),
                Arg::buf(&s.kd_flag),
                Arg::buf(&s.gcum),
                i32a(bh as i32),
                i32a(cs as i32),
            ],
        )?;
        dev.launch(
            "k_dn_kdec_grad_final",
            (bh as u32, 1, 1),
            (64, 1, 1),
            &[
                Arg::buf(&s.dk_c),
                Arg::buf(&dgcum_chunk.clone()),
                Arg::buf(&dkdec_c),
                Arg::buf(&s.k),
                Arg::buf(&s.kd_exp),
                Arg::buf(&s.kd_flag),
                i32a(bh as i32),
                i32a(cs as i32),
                i32a(hd as i32),
            ],
        )?;
        // scatter chunk grads into token accumulators
        scatter_add_hd(dev, s, c, &s.dq_hm, &s.dq_c)?;
        scatter_add_hd(dev, s, c, &s.dk_hm, &s.dk_c)?;
        scatter_add_hd(dev, s, c, &s.dv_hm, &s.dv_c)?;
        // alpha/beta chunk grads -> reverse cumsum for d_la then unpack into tokens
        let dgcum_c = dgcum_chunk.clone();
        let dla_c = dev.alloc(bh * cs)?;
        k_zero(dev, &dla_c, bh * cs)?;
        dev.launch(
            "k_dn_revcumsum",
            (bh as u32, 1, 1),
            (32, 1, 1),
            &[Arg::buf(&dla_c), Arg::buf(&dgcum_c), i32a(bh as i32), i32a(cs as i32)],
        )?;
        unpack_s_add(dev, s, c, &d_la_tok, &dla_c, true)?;
        unpack_s_add(dev, s, c, &d_bt_tok, &dbt_chunk.clone(), true)?;

        // dS_prev = dS*cdec + qs^T @ dO - W^T @ du_adj
        bgemm_tn(dev, bh, hd, hd, cs, 1.0, &s.qs, cs * hd, &s.dO, cs * hd, 0.0, &s.tmp_st, hd * hd)?;
        dev.launch(
            "k_dn_state_update",
            (grid_for(st), 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&s.tmp_st2),
                Arg::buf(&s.tmp_st),
                Arg::buf(&s.dS),
                Arg::buf(&s.cdec),
                i32a(bh as i32),
                i32a((hd * hd) as i32),
            ],
        )?;
        bgemm_tn(dev, bh, hd, hd, cs, -1.0, &s.wm, cs * hd, &s.duadj, cs * hd, 1.0, &s.tmp_st2, hd * hd)?;
        k_copy(dev, &s.dS, &s.tmp_st2, st)?;
    }

    // ---- 3) q/k L2-norm backward and flatten ----
    let dq_l2 = dev.alloc(nt_h)?;
    let dk_l2 = dev.alloc(nt_h)?;
    k_l2norm_bwd_dx(dev, &dq_l2, &s.dq_hm, &s.q_raw, &s.qnorm, bh * s.t, hd, false)?;
    k_l2norm_bwd_dx(dev, &dk_l2, &s.dk_hm, &s.k_raw, &s.knorm, bh * s.t, hd, false)?;
    heads_to_flat(dev, dq_flat, &dq_l2, s.b, s.t, nh, hd, false)?;
    heads_to_flat(dev, dk_flat, &dk_l2, s.b, s.t, nh, hd, false)?;
    heads_to_flat(dev, dv_flat, &s.dv_hm, s.b, s.t, nh, hd, false)?;
    heads_to_flat(dev, dg_flat, &s.dg_hm, s.b, s.t, nh, hd, false)?;

    // ---- 4) alpha/beta chain to raw ----
    // d_la_tok [B,NH,T] -> flat [B*T,NH]
    let d_la_flat = dev.alloc(nt_hh)?;
    let d_bt_flat = dev.alloc(nt_hh)?;
    bht_to_bt(dev, &d_la_flat, &d_la_tok, s.b, s.t, nh, false)?;
    bht_to_bt(dev, &d_bt_flat, &d_bt_tok, s.b, s.t, nh, false)?;
    let tmp = dev.alloc(nt_hh)?;
    dev.launch(
        "k_logsigmoid_clamp8_bwd",
        (grid_for(nt_hh), 1, 1),
        (256, 1, 1),
        &[Arg::buf(&tmp), Arg::buf(&s.alpha_raw), Arg::buf(&d_la_flat), Arg::I64(nt_hh as i64)],
    )?;
    k_copy(dev, d_alpha_flat, &tmp, nt_hh)?;
    dev.launch(
        "k_sigmoid_bwd",
        (grid_for(nt_hh), 1, 1),
        (256, 1, 1),
        &[Arg::buf(&tmp), Arg::buf(&s.beta_raw), Arg::buf(&d_bt_flat), Arg::I64(nt_hh as i64), i32a(0)],
    )?;
    k_copy(dev, d_beta_flat, &tmp, nt_hh)?;
    Ok(())
}
