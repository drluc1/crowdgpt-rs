mod backend;
mod client;
mod data;
mod delta;
mod engine;
mod http;
mod params;
mod rng;

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use engine::Engine;
use params::N_LAYERS;
use serde_json::json;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// CrowdGPT GPU client (CUDA, ROCm, Metal): the default mode is the volunteer client that
/// talks to a CrowdGPT coordinator (v4.27 protocol); `--bench` keeps the
/// local training-step throughput benchmark.
#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Run the local throughput benchmark instead of the volunteer client
    #[arg(long)]
    bench: bool,

    // ------------------------------------------------------------------
    // Volunteer client options
    // ------------------------------------------------------------------
    /// Coordinator URL
    #[arg(long, default_value = client::DEFAULT_SERVER)]
    server: String,
    /// Account username (for --login, --register, or direct login)
    #[arg(long)]
    user: Option<String>,
    /// Account password (or CROWDGPT_PASSWORD)
    #[arg(long)]
    password: Option<String>,
    /// Email for --register (or CROWDGPT_EMAIL)
    #[arg(long)]
    email: Option<String>,
    /// Auth token (or CROWDGPT_TOKEN)
    #[arg(long)]
    token: Option<String>,
    /// Train anonymously without an account
    #[arg(long)]
    anon: bool,
    /// Log in with --user/--password, save the session, and exit
    #[arg(long)]
    login: bool,
    /// Create an account, save the session, and exit
    #[arg(long)]
    register: bool,
    /// Stop after this many rounds (0 = run until stopped)
    #[arg(long, default_value_t = 0)]
    rounds: usize,
    /// Train without the engram table (also applies to --bench)
    #[arg(long)]
    no_engram: bool,
    /// Cap the GPU memory budget in GiB (0 = auto)
    #[arg(long, default_value_t = 0.0)]
    vram_gb: f64,
    /// Directory for auth token, device id, checkpoints and HF weight cache
    #[arg(long)]
    state_dir: Option<PathBuf>,
    /// Sparse container: sk2 (default) or sk1
    #[arg(long)]
    sparse_container: Option<String>,
    /// Training precision: auto (bf16 on CUDA/ROCm, fp32 on Metal), fp32 or bf16
    #[arg(long)]
    dtype: Option<String>,
    /// Fetch task metadata only and exit (0 ok, 5 no task)
    #[arg(long)]
    dry_run: bool,
    /// Disable Hugging Face weight downloads (force the coordinator stream)
    #[arg(long)]
    no_hf: bool,

    // ------------------------------------------------------------------
    // Benchmark options (used with --bench)
    // ------------------------------------------------------------------
    /// Timed micro-steps
    #[arg(long, default_value_t = 4)]
    steps: usize,
    /// Untimed micro-steps before the timed run (followed by one window end)
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    /// Micro-batch size
    #[arg(long, default_value_t = 2)]
    batch: usize,
    /// Sequence length
    #[arg(long, default_value_t = 2048)]
    seq: usize,
    /// Micro-steps per optimizer step (default: round(131072 / (batch*seq)))
    #[arg(long)]
    accum: Option<usize>,
    /// Model safetensors file (default: newest model__*.safetensors in --blobs-dir)
    #[arg(long)]
    model: Option<PathBuf>,
    /// Engram safetensors file (default: newest engram__*.safetensors in --blobs-dir)
    #[arg(long)]
    engram: Option<PathBuf>,
    /// Directory holding downloaded checkpoint blobs
    #[arg(long)]
    blobs_dir: Option<PathBuf>,
    /// Write the JSON result to this file as well as stdout
    #[arg(long)]
    out: Option<PathBuf>,
    /// RNG seed for token batches
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Optional raw little-endian i32 input tokens [batch*seq] for fixed inputs
    #[arg(long)]
    x_file: Option<PathBuf>,
    /// Optional raw little-endian i32 target tokens [batch*seq] for fixed inputs
    #[arg(long)]
    y_file: Option<PathBuf>,
    /// Print per-step diagnostics to stderr
    #[arg(long)]
    debug: bool,
    /// Print per-parameter dense gradient norms after the first warm-up micro-step
    #[arg(long)]
    grad_report: bool,
}

fn expand_tilde(p: PathBuf) -> PathBuf {
    if let Ok(s) = p.strip_prefix("~") {
        if let Some(home) = std::env::var_os("HOME") {
            return Path::new(&home).join(s);
        }
    }
    p
}

fn read_tokens(path: &Path, expected: usize) -> Result<Vec<i32>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if bytes.len() != expected * 4 {
        bail!(
            "{}: got {} bytes, expected {} ({} i32 tokens)",
            path.display(),
            bytes.len(),
            expected * 4,
            expected
        );
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn round_to(x: f64, digits: i32) -> f64 {
    let m = 10f64.powi(digits);
    (x * m).round() / m
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !args.bench {
        return run_volunteer_client(args);
    }
    run_bench(args)
}

fn run_volunteer_client(args: Args) -> Result<()> {
    let state_dir = args
        .state_dir
        .as_deref()
        .map(|p| expand_tilde(p.to_path_buf()))
        .unwrap_or_else(client::default_state_dir);
    let use_hf_weights = !args.no_hf
        && std::env::var("CROWDGPT_HF_WEIGHTS")
            .map(|v| {
                let s = v.trim().to_ascii_lowercase();
                !(s == "0" || s == "false" || s == "no" || s == "off")
            })
            .unwrap_or(true);
    let cfg = client::ClientConfig {
        server: args.server.trim_end_matches('/').to_string(),
        user: args.user,
        password: args.password,
        email: args.email,
        token: args.token,
        anon: args.anon,
        login: args.login,
        register: args.register,
        rounds: args.rounds,
        no_engram: args.no_engram,
        vram_gb: args.vram_gb,
        state_dir,
        sparse_container: args.sparse_container.unwrap_or_default(),
        use_hf_weights,
        dry_run: args.dry_run,
        dtype: args.dtype,
    };
    match client::run_client(cfg) {
        Ok(code) => {
            if code == 0 {
                Ok(())
            } else {
                std::process::exit(code);
            }
        }
        Err(e) => {
            let code = match e.downcast_ref::<client::ClientError>() {
                Some(client::ClientError::CoordinatorRejected { .. }) => 7,
                Some(client::ClientError::CohortAbort(_)) => 6,
                Some(client::ClientError::UploadUnconfirmed(_)) => 1,
                None => 1,
            };
            eprintln!("{e:#}");
            std::process::exit(code);
        }
    }
}

fn run_bench(args: Args) -> Result<()> {
    if args.batch == 0 || args.seq == 0 {
        bail!("--batch and --seq must be >= 1");
    }
    let nt = args.batch * args.seq;
    let accum = args
        .accum
        .unwrap_or_else(|| ((131072.0f64 / nt as f64).round() as usize).max(1));
    if accum == 0 {
        bail!("--accum must be >= 1");
    }

    let default_blobs = expand_tilde(PathBuf::from(
        "~/.local/share/crowdgpt/checkpoints/hf_weights/blobs",
    ));
    let blobs_dir = args.blobs_dir.as_deref().unwrap_or(&default_blobs);
    let model_path = match &args.model {
        Some(p) => expand_tilde(p.clone()),
        None => params::find_latest_blob(blobs_dir, "model__")?,
    };
    let engram_path = if args.no_engram {
        None
    } else {
        Some(match &args.engram {
            Some(p) => expand_tilde(p.clone()),
            None => params::find_latest_blob(blobs_dir, "engram__")?,
        })
    };

    let gpu = backend::Device::new()?;
    let dtype = args
        .dtype
        .clone()
        .or_else(|| std::env::var("CROWDGPT_DTYPE").ok())
        .unwrap_or_else(|| "auto".into())
        .trim()
        .to_ascii_lowercase();
    let precision = match dtype.as_str() {
        "" | "auto" => match gpu.kind() {
            backend::BackendKind::Metal => backend::Precision::Fp32,
            _ => backend::Precision::Bf16,
        },
        "bf16" | "bfloat16" => backend::Precision::Bf16,
        "fp32" | "float32" => backend::Precision::Fp32,
        other => bail!("unknown --dtype {other} (expected auto|fp32|bf16)"),
    };
    if args.debug {
        eprintln!("GPU: {} ({})", gpu.info(), gpu.backend_version());
        eprintln!("precision: {}", precision.label());
        eprintln!("model: {}", model_path.display());
        match &engram_path {
            Some(p) => eprintln!("engram: {}", p.display()),
            None => eprintln!("engram: off"),
        }
    }

    let load_t0 = Instant::now();
    let mut eng = match &engram_path {
        Some(ep) => Engine::new(
            gpu,
            &model_path,
            ep,
            args.batch,
            args.seq,
            args.seed,
            precision,
        ),
        None => Engine::new_no_engram(gpu, &model_path, args.batch, args.seq, args.seed, precision),
    }
    .context("engine init")?;
    if args.debug {
        eprintln!(
            "loaded in {:.2}s; {}",
            load_t0.elapsed().as_secs_f64(),
            eng.gpu.info()
        );
    }

    let fixed_x = match &args.x_file {
        Some(p) => Some(read_tokens(&expand_tilde(p.clone()), nt)?),
        None => None,
    };
    let fixed_y = match &args.y_file {
        Some(p) => Some(read_tokens(&expand_tilde(p.clone()), nt)?),
        None => None,
    };
    if fixed_x.is_some() != fixed_y.is_some() {
        bail!("--x-file and --y-file must be given together");
    }

    let mut x = vec![0i32; nt];
    let mut y = vec![0i32; nt];
    let ls = 1.0f32 / accum as f32;

    let fill_batch =
        |eng: &mut Engine, x: &mut Vec<i32>, y: &mut Vec<i32>| match (&fixed_x, &fixed_y) {
            (Some(xf), Some(yf)) => {
                x.copy_from_slice(xf);
                y.copy_from_slice(yf);
            }
            _ => {
                eng.fill_random(x);
                eng.fill_random(y);
            }
        };

    // Warm-up micro-steps accumulate grads just like the bench; the following
    // window_end steps the optimizers once and allocates the Adam state.
    for w in 0..args.warmup {
        fill_batch(&mut eng, &mut x, &mut y);
        let loss = eng.micro_step(&x, &y, ls)?;
        if args.debug {
            eprintln!("warmup micro {w}: loss {loss:.6}");
        }
        if args.grad_report && w == 0 {
            for (name, norm) in eng.grad_norms()? {
                eprintln!("GRADNORM {name} {norm:.10e}");
            }
        }
    }
    if args.warmup > 0 {
        let (end, norm, finite) = eng.window_end()?;
        if args.debug {
            eprintln!(
                "warmup window_end {:.6}s norm {:.6} finite {}",
                end, norm, finite
            );
        }
    }

    eng.gpu.sync()?;
    let t0 = Instant::now();
    let mut losses = Vec::with_capacity(args.steps);
    for _ in 0..args.steps {
        fill_batch(&mut eng, &mut x, &mut y);
        let loss = eng.micro_step(&x, &y, ls)?;
        losses.push(loss);
    }
    eng.gpu.sync()?;
    let micro = t0.elapsed().as_secs_f64() / args.steps.max(1) as f64;

    let (end, norm, finite) = eng.window_end()?;
    if args.debug {
        eprintln!("window_end {:.6}s norm {:.6} finite {}", end, norm, finite);
    }

    let per_step = micro + end / accum as f64;
    let seconds = per_step * args.steps as f64;
    let tokens = (args.steps * args.batch * args.seq) as f64;
    let tokens_per_second = if seconds > 0.0 { tokens / seconds } else { 0.0 };
    let tokens_per_gpu_day = (tokens_per_second * 86400.0) as u64;
    let first_loss = losses.first().copied().unwrap_or(0.0);
    let last_loss = losses.last().copied().unwrap_or(0.0);
    let peak_reserved_gb = eng.reserved_bytes() as f64 / 1024.0f64.powi(3);

    let round_steps = 500usize;
    let round_seq = 2048usize;
    let round_hours = round_steps as f64 * round_seq as f64 / tokens_per_second.max(1e-9) / 3600.0;
    let total_params = params::EXPECTED_MODEL_NUMEL
        + if engram_path.is_some() {
            params::EXPECTED_ENGRAM_NUMEL
        } else {
            0
        };

    let kind = eng.gpu.kind();
    let (backend_name, device_name) = match kind {
        backend::BackendKind::Cuda => ("cuda", "cuda:0"),
        backend::BackendKind::Rocm => ("rocm", "rocm:0"),
        backend::BackendKind::Metal => ("mps", "mps:0"),
    };
    let cuda_ver = if kind == backend::BackendKind::Cuda {
        serde_json::json!(eng.gpu.backend_version())
    } else {
        serde_json::Value::Null
    };
    let hip_ver = if kind == backend::BackendKind::Rocm {
        serde_json::json!(eng.gpu.backend_version())
    } else {
        serde_json::Value::Null
    };
    let result = json!({
        "schema": "ng-throughput-1",
        "engine": "crowdgpt-rs",
        "device": device_name,
        "backend": backend_name,
        "torch": serde_json::Value::Null,
        "hip": hip_ver,
        "cuda": cuda_ver,
        "config": {
            "seq": args.seq,
            "batch": args.batch,
            "preset": "real",
            "layers": N_LAYERS,
            "trimmedLayers": 0,
            "attention": "crowdgpt-rs",
            "attentionPolicy": "manual",
            "attentionTried": [],
            "compile": "off",
            "compiledBlocks": 0,
            "gpuLayers": N_LAYERS,
            "headOnGpu": true,
            "lossCheckpointing": true,
            "checkpointing": true,
            "weightDtype": precision.label(),
            "model": "Crowd-v1.6",
            "engram": engram_path.is_some(),
        },
        "params": total_params,
        "throughput": {
            "steps": args.steps,
            "batch": args.batch,
            "seq": args.seq,
            "accum": accum,
            "microStepSeconds": round_to(micro, 6),
            "windowEndSeconds": round_to(end, 6),
            "seconds": round_to(seconds, 4),
            "tokens": tokens as u64,
            "tokensPerSecond": round_to(tokens_per_second, 2),
            "tokensPerGpuDay": tokens_per_gpu_day,
            "peakReservedGb": round_to(peak_reserved_gb, 2),
            "firstLoss": round_to(first_loss as f64, 6),
            "lastLoss": round_to(last_loss as f64, 6),
            "autocast": {
                "enabled": precision == backend::Precision::Bf16,
                "dtype": if precision == backend::Precision::Bf16 { "torch.bfloat16" } else { "torch.float32" },
            },
            "lossChunk": params::LOSS_CHUNK,
        },
        "projection": {
            "roundSteps": round_steps,
            "roundSeq": round_seq,
            "devices": 1,
            "roundHours": round_to(round_hours, 2),
            "tokensPerGpuDay": tokens_per_gpu_day,
            "tokensPerDayAtThisSize": (tokens_per_second * 86400.0) as u64,
        },
    });

    let text = serde_json::to_string_pretty(&result)?;
    println!("{text}");
    if let Some(out) = &args.out {
        let out = expand_tilde(out.clone());
        std::fs::write(&out, format!("{text}\n"))
            .map_err(|e| anyhow!("write {}: {e}", out.display()))?;
    }
    let _ = std::io::stdout().flush();
    Ok(())
}
