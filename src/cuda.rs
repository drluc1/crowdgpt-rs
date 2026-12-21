use anyhow::{anyhow, Result};
use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaContext, CudaFunction, CudaStream};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::collections::HashMap;
use std::sync::Arc;

pub const KERNEL_NAMES: &[&str] = &[
    "k_zero",
    "k_copy",
    "k_scale",
    "k_add_inplace",
    "k_add_out",
    "k_add_scaled",
    "k_embed_add",
    "k_embed_bwd",
    "k_rope_fwd",
    "k_rope_bwd_flat",
    "k_kv_expand",
    "k_expand_flat",
    "k_k_reduce_rope_bwd_flat",
    "k_v_reduce_flat",
    "k_oh_to_flat",
    "k_flat_to_oh",
    "k_ln_fwd",
    "k_ln_bwd_dx",
    "k_ln_bwd_params",
    "k_softmax_causal",
    "k_softmax_causal_bwd",
    "k_swiglu_fwd",
    "k_swiglu_bwd",
    "k_ce_grad",
    "k_sumsq",
    "k_pack_rows",
    "k_unpack_rows",
];

#[derive(Clone)]
pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub blas: Arc<CudaBlas>,
    funcs: Arc<HashMap<&'static str, CudaFunction>>,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let ctx = CudaContext::new(0).map_err(|e| anyhow!("CudaContext::new: {e}"))?;
        let stream = ctx.default_stream();
        let src = include_str!("kernels.cu");
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|e| anyhow!("compute_capability: {e}"))?;
        let arch: &'static str =
            Box::leak(format!("compute_{major}{minor}").into_boxed_str());
        let ptx = compile_ptx_with_opts(
            src,
            CompileOptions {
                arch: Some(arch),
                ..Default::default()
            },
        )
        .map_err(|e| anyhow!("nvrtc compile failed for {arch}: {e}"))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| anyhow!("load_module failed: {e}"))?;
        let mut funcs = HashMap::new();
        for &name in KERNEL_NAMES {
            let f = module
                .load_function(name)
                .map_err(|e| anyhow!("load_function {name}: {e}"))?;
            funcs.insert(name, f);
        }
        let blas = Arc::new(CudaBlas::new(stream.clone()).map_err(|e| anyhow!("CudaBlas::new: {e}"))?);
        Ok(Self {
            ctx,
            stream,
            blas,
            funcs: Arc::new(funcs),
        })
    }

    pub fn func(&self, name: &str) -> &CudaFunction {
        self.funcs
            .get(name)
            .unwrap_or_else(|| panic!("missing kernel function {name}"))
    }

    pub fn sync(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|e| anyhow!("stream synchronize: {e}"))
    }

    pub fn name(&self) -> String {
        self.ctx.name().unwrap_or_else(|_| "unknown".into())
    }

    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        self.ctx
            .compute_capability()
            .map_err(|e| anyhow!("compute_capability: {e}"))
    }

    pub fn mem_info_gb(&self) -> (f64, f64) {
        let (free, total) = self.ctx.mem_get_info().unwrap_or((0, 0));
        (free as f64 / 1024.0f64.powi(3), total as f64 / 1024.0f64.powi(3))
    }

    pub fn info(&self) -> String {
        let name = self.ctx.name().unwrap_or_else(|_| "?".into());
        let (free, _) = self.ctx.mem_get_info().unwrap_or((0, 0));
        format!("{} (free {:.0} MiB)", name, free as f64 / 1048576.0)
    }
}

// Launch a kernel with a list of already-built arguments. Arguments must be
// values that live for the duration of the launch call (views, locals, etc.).
#[macro_export]
macro_rules! klaunch {
    ($gpu:expr, $name:expr, $grid:expr, $block:expr, $($arg:expr),* $(,)?) => {{
        use cudarc::driver::PushKernelArg;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: $grid,
            block_dim: $block,
            shared_mem_bytes: 0,
        };
        let mut b = $gpu.stream.launch_builder($gpu.func($name));
        let res = unsafe { b $( .arg($arg) )* .launch(cfg) };
        res.unwrap_or_else(|e| panic!("kernel {} launch failed: {:?}", $name, e));
    }};
}
