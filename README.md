# crowdgpt-rs

Rust + CUDA port of the CrowdGPT volunteer client (`client.py`, protocol v4.27)
for the **Crowd-v1.6** model in fp32. It has two modes:

- **volunteer client** (the default): logs in, fetches tasks from the coordinator,
  trains on the local GPU and uploads the sparse delta;
- **`--bench`**: the local training-step throughput benchmark, which prints the
  same JSON as `CrowdGPT/tools/bench_throughput.py`.

What one `micro_step` does:

- token embedding + hashed bigram **engram** lookup (host table, uploaded rows)
- 24 pre-LN transformer blocks with RoPE, GQA (16 query / 4 KV heads, 96 dim),
  chunked causal attention (256-query chunks), SwiGLU MLP
- activation checkpointing: saves only the 25 residual-stream checkpoints
  (`~600 MiB` at bs=2, seq=2048) and recomputes each block in backward
- final LayerNorm + **fused chunked cross-entropy head** (vocab 151669,
  loss chunk 256, tied `wte` weight): forward + loss + gradients in one pass
- backward for all blocks, embedding and engram (sparse host gradient map)
- dense AdamW (`lr=1e-4, betas=(0.9,0.95), wd=0.01`, no decay on 1-D params and
  `wte`) with host fp32 master weights/moments, gradient norm clip at 1.0,
  finite guard, engram sparse Adam (`lr=1e-4, betas=(0.9,0.999)`), and the
  `_wte_project_step` shared-component projection (`beta=0.1`).

## Requirements

- **Linux** (x86_64) and Rust 1.85 or newer (edition 2024).
- **An NVIDIA GPU with compute capability 5.0 to 9.0**: Maxwell, Pascal, Volta,
  Turing, Ampere, Ada and Hopper (GTX 900/10 series, RTX 20/30/40 series and the
  matching data-centre cards). The kernels are compiled at runtime by NVRTC for
  the GPU it finds, so there is no per-card build.
  Blackwell cards (RTX 50 series, compute capability 10.x/12.x) are **not
  supported yet**: NVRTC 12.4 cannot target them.
- **A driver for CUDA 12.4 or newer** (R550+).
- **About 7 GB of free VRAM**: weights and gradients stay on the GPU in fp32.
  The benchmark peaks at 6.4 GB at batch 2 × 2048 tokens; the client picks the
  batch size from the memory it finds free.
- **NVRTC 12.4 and cuBLAS 12.4.** They are not linked at build time: `run.sh`
  loads them from the `nvidia` pip packages. If you already run the Python
  CrowdGPT client, its venv is found automatically. Otherwise:

  ```bash
  python3 -m venv ~/cuda124
  ~/cuda124/bin/pip install "nvidia-cuda-nvrtc-cu12==12.4.*" "nvidia-cublas-cu12==12.4.*"
  export CROWDGPT_NVIDIA_DIR=$(echo ~/cuda124/lib/python3*/site-packages/nvidia)
  ```

So far it has only been tested on a GTX 1080 Ti (sm_61).

## Build and run

`run.sh` sets `LD_LIBRARY_PATH` to the CUDA 12.4 libraries (with a small shim
for the unversioned `libnvrtc.so` / `libcublas*.so` names) and runs the release
binary.

```bash
git clone https://github.com/jpmlima/crowdgpt-rs
cd crowdgpt-rs
cargo build --release
cargo test --release
```

## Volunteer client

```bash
./run.sh --login --user NAME          # asks for the password, saves the session
./run.sh --register --user NAME --email ADDR
./run.sh --dry-run                    # fetch task metadata only (exit 0 ok, 5 no task)
./run.sh                              # train until stopped
./run.sh --rounds 1                   # train one round and exit
```

The session, device id, throughput history and Hugging Face weight cache live in
`~/.local/share/crowdgpt/checkpoints` (shared with the Python client; override with
`--state-dir` or `CROWDGPT_STATE_DIR`). Other options:

- `--server URL` coordinator; `--token T` / `CROWDGPT_TOKEN`; `--user` + `--password`
  / `CROWDGPT_PASSWORD` for a one-off login; `--anon` to train without an account
- `--no-engram` (or `CROWDGPT_ENGRAM=0`) to train without the engram table
- `--vram-gb N` caps the GPU memory budget (default: free memory minus 1.5 GB)
- `--sparse-container sk2|sk1` (or `CROWDGPT_SPARSE_CONTAINER`), default `sk2`
- `--no-hf` (or `CROWDGPT_HF_WEIGHTS=0`) streams weights from the coordinator
  instead of downloading them from Hugging Face

Exit codes: `0` ok, `1` error, `2` authentication/usage error, `5` no task
(`--dry-run`), `6` cohort abort, `7` coordinator rejected this client.

## Benchmark

```bash
./run.sh --bench --steps 4 --warmup 1 --batch 2 --seq 2048 --out /tmp/bench_rs.json
```

By default it picks the newest `model__*.safetensors` and
`engram__*.safetensors` from
`~/.local/share/crowdgpt/checkpoints/hf_weights/blobs`; override with
`--model`, `--engram` or `--blobs-dir`. Other options:

- `--steps N --warmup N --batch N --seq N`
- `--no-engram` benchmarks the model without the engram table
- `--accum N` (default `max(1, round(131072 / (batch*seq)))`, i.e. 32 for bs=2, seq=2048)
- `--seed N` for the token RNG
- `--x-file FILE --y-file FILE`: raw little-endian i32 `batch*seq` tokens for
  reproducible verification against a reference
- `--debug`: timings, loss, gradient norm on stderr
- `--grad-report`: per-parameter dense gradient norms after the first warm-up step

## License

GPL-3.0, the same license as [CrowdGPT](https://github.com/Vxtzq/CrowdGPT), of
which this is a port. See [LICENSE](./LICENSE).
