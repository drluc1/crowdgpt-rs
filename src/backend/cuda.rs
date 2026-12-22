//! NVIDIA CUDA backend (driver API + cuBLAS + NVRTC).
//!
//! The library is loaded dynamically by `cudarc` (`dynamic-loading`), so the
//! binary has no link-time dependency on CUDA. Kernels are compiled at first
//! startup by NVRTC for the compute capability of the card in use.

use anyhow::{Result, anyhow};
use cudarc::cublas::CudaBlas;
use cudarc::cublas::sys as blas_sys;
use cudarc::driver::sys as cu_sys;
use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use super::{Arg, Backend, BackendKind, Buf};

pub struct CudaBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<cudarc::driver::CudaStream>,
    blas: Arc<CudaBlas>,
    funcs: Arc<HashMap<&'static str, CudaFunction>>,
    name: String,
    cc: (i32, i32),
    pool: Arc<Mutex<BlockCache>>,
    /// `k_f32_to_bf16_bits` when bf16 GEMMs run on cuBLAS bf16 (tensor cores
    /// on compute capability >= 8.0); `None` keeps the f32 SGEMM emulation.
    bf16_cvt: Option<CudaFunction>,
}

/// Caching allocator. `cuMemFree` synchronizes the whole device, so freeing the
/// per-call scratch of every backward stalls the CPU behind the GPU hundreds of
/// times per step. Freed blocks go back to a free list keyed by size and the
/// next allocation of that size reuses them. Every kernel and copy runs on the
/// one stream, so a block freed after its last use was enqueued is safe to hand
/// to the next work enqueued on that stream. When `cuMemAlloc` fails, the cache
/// is released and the allocation retried, so peak usage never exceeds what the
/// driver could give without the cache.
#[derive(Default)]
struct BlockCache {
    /// Live blocks: device pointer -> size in bytes.
    live: HashMap<u64, usize>,
    /// Free blocks by size.
    free: HashMap<usize, Vec<u64>>,
    cached_bytes: usize,
    /// Sum of live block sizes, and the high-water mark of live + cached
    /// (what PyTorch reports as reserved memory).
    live_bytes: usize,
    peak_reserved: usize,
    disabled: bool,
}

impl BlockCache {
    fn release_all(&mut self) {
        for (_, ptrs) in self.free.drain() {
            for p in ptrs {
                unsafe {
                    let _ = cu_sys::cuMemFree_v2(p as cu_sys::CUdeviceptr);
                }
            }
        }
        self.cached_bytes = 0;
    }
}

impl CudaBackend {
    pub fn new() -> Result<Self> {
        if !nvidia_driver_present() {
            return Err(anyhow!("libcuda.so.1 not found"));
        }
        let ctx = CudaContext::new(0).map_err(|e| anyhow!("CudaContext::new: {e:?}"))?;
        let stream = ctx.default_stream();
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|e| anyhow!("compute_capability: {e:?}"))?;
        let src = include_str!("../kernels.cu");
        let arch: &'static str = Box::leak(format!("compute_{major}{minor}").into_boxed_str());
        let opts = CompileOptions {
            arch: Some(arch),
            // Match PyTorch's default math (no fast-math, no flush-to-zero).
            ftz: Some(false),
            prec_div: Some(true),
            prec_sqrt: Some(true),
            fmad: Some(true),
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(src, opts)
            .map_err(|e| anyhow!("NVRTC compile for {arch}: {e}"))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| anyhow!("load_module: {e:?}"))?;
        let mut funcs = HashMap::new();
        for &kname in super::KERNEL_NAMES {
            let f = module
                .load_function(kname)
                .map_err(|e| anyhow!("load_function {kname}: {e:?}"))?;
            funcs.insert(kname, f);
        }
        let blas =
            Arc::new(CudaBlas::new(stream.clone()).map_err(|e| anyhow!("CudaBlas::new: {e:?}"))?);
        let name = ctx.name().unwrap_or_else(|_| "CUDA GPU".into());
        let bf16_cvt = module.load_function("k_f32_to_bf16_bits").ok();
        let mut me = Self {
            ctx,
            stream,
            blas,
            funcs: Arc::new(funcs),
            name,
            cc: (major, minor),
            pool: Arc::new(Mutex::new(BlockCache {
                disabled: crate::env_flag("CROWDGPT_NO_ALLOC_CACHE"),
                ..Default::default()
            })),
            bf16_cvt: None,
        };
        // CROWDGPT_BF16_GEMM=native forces cuBLAS bf16 GEMMs (e.g. to check them
        // on a pre-Ampere card, where cuBLAS runs them without tensor cores);
        // =emulate keeps the f32 SGEMM path. Default: native on cc >= 8.0.
        let want_native = match std::env::var("CROWDGPT_BF16_GEMM")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "native" | "1" | "on" => true,
            "emulate" | "emulated" | "0" | "off" => false,
            _ => major >= 8,
        };
        if want_native {
            me.bf16_cvt = bf16_cvt;
            match me.probe_bf16_gemm() {
                Ok(()) => {}
                Err(e) => {
                    eprintln!(
                        "bf16 GEMM via cuBLAS unavailable ({e}); emulating bf16 with f32 SGEMM"
                    );
                    me.bf16_cvt = None;
                }
            }
        }
        Ok(me)
    }

    /// Allocate a raw device block through the block cache.
    fn raw_alloc(&self, bytes: usize) -> Result<u64> {
        let bytes = bytes.max(4).div_ceil(512) * 512;
        let mut pool = self.pool.lock().unwrap();
        let reused = pool.free.get_mut(&bytes).and_then(|v| v.pop());
        let dptr = match reused {
            Some(p) => {
                pool.cached_bytes -= bytes;
                p
            }
            None => {
                self.ctx.bind_to_thread().ok();
                let mut dptr: cu_sys::CUdeviceptr = 0;
                let mut r = unsafe { cu_sys::cuMemAlloc_v2(&mut dptr, bytes) };
                if r != cu_sys::CUresult::CUDA_SUCCESS && pool.cached_bytes > 0 {
                    pool.release_all();
                    r = unsafe { cu_sys::cuMemAlloc_v2(&mut dptr, bytes) };
                }
                if r != cu_sys::CUresult::CUDA_SUCCESS {
                    return Err(anyhow!("cuMemAlloc_v2({bytes}): {r:?}"));
                }
                dptr as u64
            }
        };
        pool.live.insert(dptr, bytes);
        pool.live_bytes += bytes;
        pool.peak_reserved = pool.peak_reserved.max(pool.live_bytes + pool.cached_bytes);
        Ok(dptr)
    }

    /// Write `n` f32 values at `src` as packed bf16 bits at `dst` (RNE).
    fn to_bf16_bits(&self, f: &CudaFunction, dst: u64, src: u64, n: usize) -> Result<()> {
        let mut a_dst = dst;
        let mut a_src = src;
        let mut a_n = n as i64;
        let mut ptrs: [*mut c_void; 3] = [
            &mut a_dst as *mut u64 as *mut c_void,
            &mut a_src as *mut u64 as *mut c_void,
            &mut a_n as *mut i64 as *mut c_void,
        ];
        let grid = n.div_ceil(4 * 256).clamp(1, 4096) as u32;
        unsafe {
            cu_sys::cuLaunchKernel(
                f.cu_function(),
                grid,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.cu_stream(),
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
            .result()
            .map_err(|e| anyhow!("cuLaunchKernel k_f32_to_bf16_bits: {e:?}"))
        }
    }

    /// Row-major C = alpha * op(bf16(A)) * op(bf16(B)) + beta * C with f32
    /// accumulation and f32 C, through cuBLAS bf16 GEMM.
    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_raw(
        &self,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: u64,
        lda: usize,
        b: u64,
        ldb: usize,
        beta: f32,
        c: u64,
        ldc: usize,
    ) -> Result<()> {
        let f = self
            .bf16_cvt
            .as_ref()
            .ok_or_else(|| anyhow!("bf16 GEMM is not enabled on this device"))?;
        if m == 0 || n == 0 {
            return Ok(());
        }
        // Elements spanned by each operand: rows * ld, minus the tail of the last row.
        let (a_rows, a_cols) = if op_a { (k, m) } else { (m, k) };
        let (b_rows, b_cols) = if op_b { (n, k) } else { (k, n) };
        let a_n = if a_rows == 0 {
            0
        } else {
            (a_rows - 1) * lda + a_cols
        };
        let b_n = if b_rows == 0 {
            0
        } else {
            (b_rows - 1) * ldb + b_cols
        };
        let a_bytes = (a_n * 2).div_ceil(256) * 256;
        let scratch = self.raw_alloc(a_bytes + b_n * 2)?;
        let a16 = scratch;
        let b16 = scratch + a_bytes as u64;
        let res = (|| -> Result<()> {
            self.ctx.bind_to_thread().ok();
            if a_n > 0 {
                self.to_bf16_bits(f, a16, a, a_n)?;
            }
            if b_n > 0 {
                self.to_bf16_bits(f, b16, b, b_n)?;
            }
            let transa = if op_b {
                blas_sys::cublasOperation_t::CUBLAS_OP_T
            } else {
                blas_sys::cublasOperation_t::CUBLAS_OP_N
            };
            let transb = if op_a {
                blas_sys::cublasOperation_t::CUBLAS_OP_T
            } else {
                blas_sys::cublasOperation_t::CUBLAS_OP_N
            };
            let st = unsafe {
                blas_sys::cublasGemmEx(
                    *self.blas.handle(),
                    transa,
                    transb,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha as *const f32 as *const c_void,
                    b16 as *const c_void,
                    blas_sys::cudaDataType_t::CUDA_R_16BF,
                    ldb as i32,
                    a16 as *const c_void,
                    blas_sys::cudaDataType_t::CUDA_R_16BF,
                    lda as i32,
                    &beta as *const f32 as *const c_void,
                    c as *mut c_void,
                    blas_sys::cudaDataType_t::CUDA_R_32F,
                    ldc as i32,
                    blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            };
            self.check(st)
        })();
        // The block goes back to the cache; work enqueued later on the one
        // stream runs after this GEMM, so reusing it is safe.
        self.free_raw(scratch)?;
        res
    }

    /// One small bf16 GEMM checked against the exact result.
    fn probe_bf16_gemm(&self) -> Result<()> {
        let (m, n, k) = (8usize, 8usize, 16usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32 - 3.0) * 0.5).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
        let mut want = vec![0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                want[r * n + c] = (0..k).map(|i| a[r * k + i] * b[i * n + c]).sum();
            }
        }
        let bytes = (m * k + k * n + m * n) * 4;
        let base = self.raw_alloc(bytes)?;
        let (pa, pb, pc) = (
            base,
            base + (m * k * 4) as u64,
            base + ((m * k + k * n) * 4) as u64,
        );
        let mut got = vec![0f32; m * n];
        let res = (|| -> Result<()> {
            self.ctx.bind_to_thread().ok();
            unsafe {
                cu_sys::cuMemcpyHtoD_v2(pa, a.as_ptr() as *const c_void, m * k * 4)
                    .result()
                    .map_err(|e| anyhow!("{e:?}"))?;
                cu_sys::cuMemcpyHtoD_v2(pb, b.as_ptr() as *const c_void, k * n * 4)
                    .result()
                    .map_err(|e| anyhow!("{e:?}"))?;
            }
            self.gemm_bf16_raw(false, false, m, n, k, 1.0, pa, k, pb, n, 0.0, pc, n)?;
            self.sync()?;
            unsafe {
                cu_sys::cuMemcpyDtoH_v2(got.as_mut_ptr() as *mut c_void, pc, m * n * 4)
                    .result()
                    .map_err(|e| anyhow!("{e:?}"))?;
            }
            Ok(())
        })();
        self.free_raw(base)?;
        res?;
        if got != want {
            return Err(anyhow!("probe result mismatch"));
        }
        Ok(())
    }

    fn check(&self, status: blas_sys::cublasStatus_t) -> Result<()> {
        if status == blas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(anyhow!("cuBLAS error {status:?}"))
        }
    }
}

fn nvidia_driver_present() -> bool {
    unsafe {
        // cudarc already loads the driver dynamically; a cheap probe via dlopen.
        let name = std::ffi::CString::new("libcuda.so.1").unwrap();
        !libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD).is_null() || {
            let h = libc::dlopen(name.as_ptr(), libc::RTLD_LAZY);
            if h.is_null() {
                false
            } else {
                libc::dlclose(h);
                true
            }
        }
    }
}

impl Backend for CudaBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn name(&self) -> String {
        self.name.clone()
    }

    fn compute_cap(&self) -> Option<(i32, i32)> {
        Some(self.cc)
    }

    fn supports_bf16(&self) -> bool {
        // PyTorch's is_bf16_supported(including_emulation=True): True on
        // compute capability >= 8 or where the bf16 tensor path is emulated.
        // We emulate bf16 exactly on every CUDA card, so report support.
        true
    }

    fn native_bf16_gemm(&self) -> bool {
        self.bf16_cvt.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_ld(
        &self,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        lda: usize,
        b: &Buf,
        ldb: usize,
        beta: f32,
        c: &Buf,
        ldc: usize,
    ) -> Result<()> {
        self.gemm_bf16_raw(
            op_a,
            op_b,
            m,
            n,
            k,
            alpha,
            a.ptr(),
            lda,
            b.ptr(),
            ldb,
            beta,
            c.ptr(),
            ldc,
        )
    }

    fn version(&self) -> String {
        // The cuBLAS library actually loaded (user-space CUDA, like
        // torch.version.cuda), e.g. 120903 -> "12.9".
        let mut v: i32 = 0;
        let st = unsafe { blas_sys::cublasGetVersion_v2(*self.blas.handle(), &mut v) };
        if st == blas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && v > 0 {
            format!("{}.{}", v / 10000, (v % 10000) / 100)
        } else {
            "unknown".into()
        }
    }

    fn alloc(&self, dev: &super::Device, bytes: usize) -> Result<Buf> {
        // The block is rounded to 512 bytes (alignment, and near-equal sizes share
        // blocks); the buffer itself keeps the requested length.
        let want = bytes.max(4);
        let dptr = self.raw_alloc(want)?;
        let bytes = want.div_ceil(512) * 512;
        Ok(Buf::from_parts(
            dev.clone(),
            dptr,
            bytes,
            0,
            want / 4,
            Box::new(()),
        ))
    }

    fn make_ptr(&self, base: u64, offset: usize) -> u64 {
        base + offset as u64
    }

    fn free_raw(&self, ptr: u64) -> Result<()> {
        let mut pool = self.pool.lock().unwrap();
        let bytes = pool.live.remove(&ptr);
        if let Some(b) = bytes {
            pool.live_bytes -= b;
        }
        if let (Some(bytes), false) = (bytes, pool.disabled) {
            pool.free.entry(bytes).or_default().push(ptr);
            pool.cached_bytes += bytes;
            return Ok(());
        }
        drop(pool);
        unsafe {
            let r = cu_sys::cuMemFree_v2(ptr as cu_sys::CUdeviceptr);
            if r != cu_sys::CUresult::CUDA_SUCCESS {
                return Err(anyhow!("cuMemFree_v2: {r:?}"));
            }
        }
        Ok(())
    }

    fn peak_reserved_bytes(&self) -> Option<u64> {
        self.pool.lock().ok().map(|p| p.peak_reserved as u64)
    }

    fn reset_peak_reserved(&self) {
        if let Ok(mut p) = self.pool.lock() {
            p.peak_reserved = p.live_bytes + p.cached_bytes;
        }
    }

    fn trim_cache(&self) {
        self.ctx.bind_to_thread().ok();
        self.pool.lock().unwrap().release_all();
    }

    fn copy_htod(&self, buf: &Buf, src: &[f32]) -> Result<()> {
        self.ctx.bind_to_thread().ok();
        unsafe {
            cu_sys::cuMemcpyHtoDAsync_v2(
                buf.ptr() as cu_sys::CUdeviceptr,
                src.as_ptr() as *const c_void,
                src.len() * 4,
                self.stream.cu_stream(),
            )
            .result()
            .map_err(|e| anyhow!("H2D copy: {e:?}"))
        }
    }

    fn copy_raw_htod(&self, buf: &Buf, bytes: &[u8]) -> Result<()> {
        self.ctx.bind_to_thread().ok();
        unsafe {
            cu_sys::cuMemcpyHtoDAsync_v2(
                buf.ptr() as cu_sys::CUdeviceptr,
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                self.stream.cu_stream(),
            )
            .result()
            .map_err(|e| anyhow!("H2D raw copy: {e:?}"))
        }
    }

    fn copy_dtoh(&self, buf: &Buf, dst: &mut [f32]) -> Result<()> {
        self.ctx.bind_to_thread().ok();
        unsafe {
            cu_sys::cuMemcpyDtoHAsync_v2(
                dst.as_mut_ptr() as *mut c_void,
                buf.ptr() as cu_sys::CUdeviceptr,
                dst.len() * 4,
                self.stream.cu_stream(),
            )
            .result()
            .map_err(|e| anyhow!("D2H copy: {e:?}"))
        }
    }

    fn copy_dtod(&self, dst: &Buf, src: &Buf) -> Result<()> {
        self.ctx.bind_to_thread().ok();
        unsafe {
            cu_sys::cuMemcpyDtoDAsync_v2(
                dst.ptr() as cu_sys::CUdeviceptr,
                src.ptr() as cu_sys::CUdeviceptr,
                dst.bytes().min(src.bytes()),
                self.stream.cu_stream(),
            )
            .result()
            .map_err(|e| anyhow!("D2D copy: {e:?}"))
        }
    }

    fn memset_zero(&self, buf: &Buf) -> Result<()> {
        self.ctx.bind_to_thread().ok();
        unsafe {
            cu_sys::cuMemsetD8Async(
                buf.ptr() as cu_sys::CUdeviceptr,
                0,
                buf.bytes(),
                self.stream.cu_stream(),
            )
            .result()
            .map_err(|e| anyhow!("memset: {e:?}"))
        }
    }

    fn sync(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|e| anyhow!("stream synchronize: {e:?}"))
    }

    fn mem_info(&self) -> (u64, u64) {
        let (free, total) = self.ctx.mem_get_info().unwrap_or((0, 0));
        // Cached free blocks are available to this process.
        let cached = self.pool.lock().map(|p| p.cached_bytes).unwrap_or(0);
        ((free + cached) as u64, total as u64)
    }

    fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[Arg],
    ) -> Result<()> {
        let func = self
            .funcs
            .get(name)
            .ok_or_else(|| anyhow!("missing CUDA kernel {name}"))?;
        self.ctx.bind_to_thread().ok();
        // Each kernel argument occupies an 8-byte slot (scalars are promoted
        // to 8-byte ABI slots; CUDA reads only the leading bytes it needs).
        let mut slots: Vec<u64> = vec![0u64; args.len()];
        let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
            match *a {
                Arg::Ptr(p) => slots[i] = p,
                Arg::I32(v) => slots[i] = v as u32 as u64,
                Arg::U32(v) => slots[i] = v as u64,
                Arg::I64(v) => slots[i] = v as u64,
                Arg::F32(v) => {
                    let bits = v.to_bits() as u64;
                    slots[i] = bits;
                }
            }
            ptrs.push(&mut slots[i] as *mut u64 as *mut c_void);
        }
        unsafe {
            cu_sys::cuLaunchKernel(
                func.cu_function(),
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                self.stream.cu_stream(),
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
            .result()
            .map_err(|e| anyhow!("cuLaunchKernel {name}: {e:?}"))
        }
    }

    fn gemm_ld(
        &self,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        lda: usize,
        b: &Buf,
        ldb: usize,
        beta: f32,
        c: &Buf,
        ldc: usize,
    ) -> Result<()> {
        // Row-major inputs viewed as column-major: C^T[n,m] = op(B)^T * op(A)^T.
        let transa = if op_b {
            blas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            blas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let transb = if op_a {
            blas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            blas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let st = unsafe {
            blas_sys::cublasSgemm_v2(
                *self.blas.handle(),
                transa,
                transb,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                b.ptr() as *const f32,
                ldb as i32,
                a.ptr() as *const f32,
                lda as i32,
                &beta,
                c.ptr() as *mut f32,
                ldc as i32,
            )
        };
        self.check(st)
    }

    #[allow(clippy::too_many_arguments)]
    fn bgemm_ld(
        &self,
        batch: usize,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        lda: usize,
        stride_a: usize,
        b: &Buf,
        ldb: usize,
        stride_b: usize,
        beta: f32,
        c: &Buf,
        ldc: usize,
        stride_c: usize,
    ) -> Result<()> {
        let transa = if op_b {
            blas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            blas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let transb = if op_a {
            blas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            blas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let st = unsafe {
            blas_sys::cublasSgemmStridedBatched(
                *self.blas.handle(),
                transa,
                transb,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                b.ptr() as *const f32,
                ldb as i32,
                stride_b as i64,
                a.ptr() as *const f32,
                lda as i32,
                stride_a as i64,
                &beta,
                c.ptr() as *mut f32,
                ldc as i32,
                stride_c as i64,
                batch as i32,
            )
        };
        self.check(st)
    }
}
