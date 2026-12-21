use anyhow::{anyhow, Result};
use cudarc::cublas::sys::cublasOperation_t as Op;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
use cudarc::driver::{DevicePtr, DevicePtrMut};

/// Row-major GEMM: C[m,n] = alpha * op(A) * op(B) + beta * C[m,n]
/// op_a=false: A is [m,k]; op_a=true: A is [k,m].
/// op_b=false: B is [k,n]; op_b=true: B is [n,k].
#[allow(clippy::too_many_arguments)]
pub fn gemm<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
    blas: &CudaBlas,
    op_a: bool,
    op_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &A,
    b: &B,
    beta: f32,
    c: &mut C,
) -> Result<()> {
    // cuBLAS is column-major: C^T[n,m] = op(B)^T[n,k] * op(A)^T[k,m]
    let (transa, lda) = if op_b {
        (Op::CUBLAS_OP_T, k)
    } else {
        (Op::CUBLAS_OP_N, n)
    };
    let (transb, ldb) = if op_a {
        (Op::CUBLAS_OP_T, m)
    } else {
        (Op::CUBLAS_OP_N, k)
    };
    let cfg = GemmConfig {
        transa,
        transb,
        m: n as i32,
        n: m as i32,
        k: k as i32,
        alpha,
        lda: lda as i32,
        ldb: ldb as i32,
        beta,
        ldc: n as i32,
    };
    unsafe { blas.gemm(cfg, b, a, c) }.map_err(|e| anyhow!("sgemm failed: {e:?}"))
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_nn<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
    blas: &CudaBlas,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &A,
    b: &B,
    beta: f32,
    c: &mut C,
) -> Result<()> {
    gemm(blas, false, false, m, n, k, alpha, a, b, beta, c)
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_nt<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
    blas: &CudaBlas,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &A,
    b: &B,
    beta: f32,
    c: &mut C,
) -> Result<()> {
    gemm(blas, false, true, m, n, k, alpha, a, b, beta, c)
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_tn<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
    blas: &CudaBlas,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &A,
    b: &B,
    beta: f32,
    c: &mut C,
) -> Result<()> {
    gemm(blas, true, false, m, n, k, alpha, a, b, beta, c)
}

/// Row-major strided-batched GEMM over `batch` matrices.
/// Same operand conventions as `gemm`; strides are in elements between batches.
#[allow(clippy::too_many_arguments)]
pub fn bgemm<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
    blas: &CudaBlas,
    batch: usize,
    op_a: bool,
    op_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &A,
    stride_a: usize,
    b: &B,
    stride_b: usize,
    beta: f32,
    c: &mut C,
    stride_c: usize,
) -> Result<()> {
    let (transa, lda) = if op_b {
        (Op::CUBLAS_OP_T, k)
    } else {
        (Op::CUBLAS_OP_N, n)
    };
    let (transb, ldb) = if op_a {
        (Op::CUBLAS_OP_T, m)
    } else {
        (Op::CUBLAS_OP_N, k)
    };
    let cfg = StridedBatchedConfig {
        gemm: GemmConfig {
            transa,
            transb,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            alpha,
            lda: lda as i32,
            ldb: ldb as i32,
            beta,
            ldc: n as i32,
        },
        batch_size: batch as i32,
        stride_a: stride_b as i64,
        stride_b: stride_a as i64,
        stride_c: stride_c as i64,
    };
    unsafe { blas.gemm_strided_batched(cfg, b, a, c) }
        .map_err(|e| anyhow!("bgemm failed: {e:?}"))
}

#[allow(clippy::too_many_arguments)]
pub fn bgemm_nn<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
    blas: &CudaBlas,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &A,
    stride_a: usize,
    b: &B,
    stride_b: usize,
    beta: f32,
    c: &mut C,
    stride_c: usize,
) -> Result<()> {
    bgemm(
        blas, batch, false, false, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bgemm_nt<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
    blas: &CudaBlas,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &A,
    stride_a: usize,
    b: &B,
    stride_b: usize,
    beta: f32,
    c: &mut C,
    stride_c: usize,
) -> Result<()> {
    bgemm(
        blas, batch, false, true, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bgemm_tn<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
    blas: &CudaBlas,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &A,
    stride_a: usize,
    b: &B,
    stride_b: usize,
    beta: f32,
    c: &mut C,
    stride_c: usize,
) -> Result<()> {
    bgemm(
        blas, batch, true, false, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
    )
}
