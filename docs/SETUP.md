# Run Neural Playground

[Overview](../README.md) · [Illustrated guide](GUIDE.md) · [How the measurements work](METHODS.md)

## Choose a host

One process serves the UI and runs the text model. Your browser can be on another computer. A phone can use the same UI, with inference on the connected host. This prototype uses PyTorch hooks and a Python server. It has no Android runtime or cloud inference API.

The reference setup uses Linux x86-64, an NVIDIA H200, FP32, Python 3.12, uv 0.12.10, Node.js 24 and npm 11. Use a CUDA host for the interactive demos. On CPU we built and loaded all 24 layer indexes, generated a short reply and checked all three hook types, including identity and restoration. The Apple MPS path remains untested. Timing and numeric results can differ across devices. The full experiment suite was developed for the reference setup.

- Install Git, Bash, [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Node.js 24 with npm](https://nodejs.org/en/download). Run the shell commands below in Bash. On Windows, use a Linux environment such as WSL2.
- Allow about **30 GiB of free disk** for a first install, including package caches. Our Linux install used roughly 5.7 GiB for Python, 166 MiB for Node, 4.3 GiB for model files, 3.6 GiB for input tables and 1.3 GiB for the finished index and maps. Disk usage varies by platform.
- FP32 weights alone need roughly 8 GiB of memory. Leave room for activations, gradients, the output vocabulary and the OS. Short prompts use less memory. The first full setup also computes the catalog in FP32. A large context window does not guarantee enough memory to fill it.
- Allow access to package registries, the Python distribution service used by uv and Hugging Face during setup. All example inputs are in the repository. Inference uses the downloaded model. The first run may take several minutes on a GPU and considerably longer on CPU.

## Install and run

If you already use pipx and nvm, these commands install the two tools. Otherwise follow the official installation links above. uv can install the Python version in `.python-version` automatically.

```bash
pipx install uv
nvm install 24
nvm use 24
```

Clone and start from the repository root.

```bash
git clone https://github.com/FeijiangHan/neural-playground.git
cd neural-playground
uv --version
node --version
npm --version
./run.sh
```

Open [http://127.0.0.1:18432](http://127.0.0.1:18432). Wait for **Qwen3.5-2B · Ready**. The page should say **Neural Playground**. Use **Ctrl+C** in the server terminal to stop it. Port 8000 is unrelated.

The launcher syncs `uv.lock` with the catalog dependency group, runs `npm ci`, builds the web client and prepares the full [reference data](#what-setup-downloads). It reuses completed work on subsequent launches. It runs a single Uvicorn worker to keep session state and model access together. Run one installer per checkout.

### Prepare before a meeting

For a timing reference, one H200 run of `./run.sh --prepare-only` took 6 minutes 23 seconds with empty Python package, npm and Hugging Face caches. It used public downloads without a Hugging Face token. This excludes loading the model into the running server. Network speed, disk and hardware can change the timing considerably.

Run the first command online. Run the remaining commands on the same machine and account. The second command checks the assets without opening a port. The third starts the app using local files only.

```bash
./run.sh --prepare-only
./run.sh --offline --prepare-only
./run.sh --offline
```

Open a second terminal in the project root. This check waits up to three minutes for model loading. It fails if the server has no signed index or lacks a fitted map.

```bash
.venv/bin/python - <<'PY'
import json, time, urllib.request
for _ in range(180):
    with urllib.request.urlopen("http://127.0.0.1:18432/api/model", timeout=10) as response:
        status = json.load(response)
    if status["status"] == "error":
        raise SystemExit(status["error"])
    if status["status"] == "ready":
        break
    time.sleep(1)
else:
    raise SystemExit("Model is still loading. Check the server log.")
assert status["checkpoint"] == "Qwen/Qwen3.5-2B"
assert status["atlas"] and {"j", "r", "jpp"} <= set(status["lenses"])
print(status["checkpoint"], status["hardware"], status["dtype"], status["revision"])
print(status["atlas"]["counts"], sorted(status["lenses"]))
PY
```

For a live smoke test, choose **Guide → Compare prompts → Lunch plans → Compare & test**. Check the two original answers, the target probability and the result of the intervention. Then choose **Adjust in Lab** and inspect the selected gain. See the [walkthrough](GUIDE.md#compare-prompts).

### Connect to a remote GPU

Start the server on the machine that owns the GPU. On a cluster, run it inside a compute allocation. Leave the server bound to loopback.

```bash
NP_LOCATION=remote ./run.sh --port 18432
```

On your laptop, replace `USER` and `GPU_HOST` with the SSH login and host. Keep this terminal open. The laptop browser uses [localhost:18432](http://localhost:18432). For a jump host, add `-J USER@GATEWAY` before the final destination.

```bash
ssh -o ExitOnForwardFailure=yes -N -L 18432:127.0.0.1:18432 USER@GPU_HOST
```

If the laptop port is busy, change only the first 18432 in the tunnel to 18433 and open `http://127.0.0.1:18433`. If the server port is busy, choose another `--port` and change the last number in the tunnel.

For a phone on a private, trusted network, you can run `./run.sh --offline --host 0.0.0.0` on the inference machine and open `http://HOST_LAN_IP:18432` on the phone. This exposes the unauthenticated service on all network interfaces. Limit access to trusted devices and prefer a tunnel for remote use. The browser sends prompts and experiment inputs to the host over that connection.

## What setup downloads

| Component | Origin | Local location |
| --- | --- | --- |
| Text checkpoint and tokenizer | [Qwen3.5-2B at 15852e8](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | Hugging Face cache or `NP_MODEL_DIR` |
| Labels, readouts, activation statistics and drivers | [Neuron Lens at 8bd29a9](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3.5/tree/8bd29a97fa0c1082e5576740f1f1c7b6a5dec50f/qwen3.5-2b) | `.work/upstream/` |
| Direct signed token rankings | Computed with the model’s own final norm and output head | `.work/upstream/direct/` |
| Searchable catalog | Built from those inputs with SQLite FTS5 | `catalog/L00.sqlite` through `L23.sqlite` and `catalog/manifest.json` |
| J and J++ maps | [Neuronpedia at d1ea7bb](https://huggingface.co/neuronpedia/jacobian-lens/tree/d1ea7bb7513efd4bb8469acc2466e2a35c9d9b33/qwen3.5-2b) | `catalog/maps/j.safetensors` and `jpp.safetensors` |
| R maps | [Standard Logits at a15b656](https://huggingface.co/stdlogits/rs-lenses-qwen3.5/tree/a15b6563e325bfef94531da3180747e8b66b2d34/qwen3.5-2b/r-lens) | `catalog/maps/r.safetensors` |

The downloaded tables, generated indexes, model weights and build products stay out of Git. In this project, *signed* means the catalog distinguishes positive and negative activations. See [data attribution](licenses/Neuron-Lens.txt) and [fitted-map attribution](licenses/Workspace-Lenses.txt). Once offline verification succeeds you may remove **only** `.work/upstream/` to reclaim space. Keep `catalog/`, the checkpoint, `.venv/` and `web/dist/` for offline use.

### Reuse prepared data on another host

Install the source and dependencies on each host. To avoid rebuilding the index, copy the complete `catalog/` directory from a matching checkout before running `./run.sh`. Keep the maps inside it. Use a complete copy of the pinned model folder with any symlinks resolved, or let the launcher download the checkpoint.

```bash
# From the new checkout, with the source installation mounted locally
cp -R /path/to/prepared-checkout/catalog .
export NP_MODEL_DIR=/absolute/path/to/complete/Qwen3.5-2B
./run.sh --prepare-only
./run.sh --offline
```

For a fully isolated machine, finish setup on that machine before disconnecting it. Python environments contain absolute paths and platform-specific libraries. Recreating them from the lockfiles avoids broken paths.

## Settings

Use `./run.sh --help` for the full flag list. To configure the shell, copy `.env.example` to `.env` once, edit it, then load it explicitly. Only source a file you trust.

```bash
cp .env.example .env
# Edit .env before continuing
set -a
source .env
set +a
./run.sh
```

| Setting | Default | Effect |
| --- | --- | --- |
| `NP_DEVICE` | `auto` | Selects CUDA, then MPS, then CPU. Force `cuda`, `cpu` or `mps` if needed. |
| `NP_DTYPE` | `float32` | `bfloat16` can reduce memory on supported devices. Rankings, edits and catalog availability can vary. Use FP32 for the guide. |
| `NP_MODEL_DIR` | Empty | Absolute path to the pinned local model directory. Setup verifies the checkpoint files. |
| `NP_LOCATION` | `local` | `remote` changes the compute badge. The SSH tunnel makes the connection. |
| `HF_HOME` | Hub default | Set this before the first download. Use the same value for offline runs and tests. |
| `NP_OFFLINE` | `0` | Set to `1` or use `--offline` to require local resources. |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | Runtime defaults | On a shared host, try `4` for both to limit CPU contention. |

Use `./run.sh --model-only` to skip reference setup for an initial model check. Missing labels, maps and related controls will be unavailable. The full demos and test suite need the default setup. The flag does not disable compatible assets already present.

## Development and tests

Run commands from the repository root. Stop the server before rebuilding the catalog. Commands that instantiate Qwen need model memory of their own. On smaller machines run them one at a time.

### Rebuild after pulling changes

```bash
./run.sh --refresh --prepare-only
./run.sh --offline
```

For hot reload, use a prepared checkout and two terminals. Use the Vite address that the second command prints. The development proxy sends `/api` to the Python process.

```bash
# Terminal 1
NP_OFFLINE=1 .venv/bin/python -m uvicorn playground.api:app --host 127.0.0.1 --port 18432 --workers 1
```

```bash
# Terminal 2
cd web
NP_API=http://127.0.0.1:18432 npm run dev
```

### Check the backend

Run after full setup. Some tests outside the `model` marker also check the installed catalog and map files.

```bash
uv lock --check
.venv/bin/ruff check playground tests tools
.venv/bin/python -m pytest -q -m "not model"
NP_OFFLINE=1 .venv/bin/python -m pytest -q
NP_OFFLINE=1 .venv/bin/python -m tools.probe
```

The last command generates a real answer. It checks identity, mute and restoration on MLP, full-attention OV and linear-attention OV channels. A mute can pass this check while leaving the top token unchanged.

### Check the browser

Start `./run.sh --offline` in a separate terminal after setup. Install [Playwright Chromium](https://playwright.dev/docs/browsers) once with network access. If the Linux host lacks system libraries, ask the machine administrator to install the Playwright browser dependencies or use `npx playwright install --with-deps chromium` on a machine you administer.

```bash
cd web
npm run typecheck
npx playwright install chromium
NP_URL=http://127.0.0.1:18432 npm test
```

To run just the targeted steering examples, use `NP_URL=http://127.0.0.1:18432 npm test -- targets.spec.ts`. Keep the configured single worker. The tests make real requests. They check exact ranks and generated tokens on the reference setup. A different dtype, kernel or device may produce different answers. Browser traces and test screenshots stay under `web/test-results/` on failure.

### Verify an exported experiment

Download a JSON file from the app. Keep the exact model revision, dtype, device and libraries. Replace the sample path with the file you downloaded. Run from the repository root.

```bash
NP_OFFLINE=1 .venv/bin/python -m tools.verify "$HOME/Downloads/my-run.json"
```

Pass more file paths to verify multiple exports in one process. The verifier repeats the recorded prompt, checks IDs, replays any edit and continuation, and verifies included readings, investigations, lens tracks or paired runs. It exits on a mismatch. Files from `tools.probe` and the panel scripts below are separate diagnostic formats.

### Optional research panels

These slower commands retain prompts and results under the ignored `.work/` directory. They do not feed the web app.

```bash
mkdir -p .work
.venv/bin/python -m tools.probe_loops --save .work/loops.json
.venv/bin/python -m tools.probe_think --example-only --output .work/thinking.json
.venv/bin/python -m tools.probe_persona --out .work/persona.json
```

### Rebuild the catalog manually

This is equivalent to the reference preparation stages. Use the pinned checkpoint and FP32. Each layer becomes a local SQLite file. The manifest records the revisions, projection checks, row counts and SHA-256 digests. A valid installation normally skips these stages.

```bash
uv sync --frozen --group catalog
.venv/bin/python -m tools.download
.venv/bin/python -m tools.fetch_lenses
NP_DTYPE=float32 .venv/bin/python -m tools.logit_lens
.venv/bin/python -m tools.compile_atlas --workers 3
.venv/bin/python -m tools.fetch_maps
.venv/bin/python -m tools.fetch_maps --check
```

Use `--jobs 2` on `tools.fetch_lenses` for a busy network, `--chunk 64` on `tools.logit_lens` to reduce temporary projection memory or `--workers 1` on `tools.compile_atlas` to limit CPU memory. When rebuilding on another host, copy the entire finished `catalog/` together. The app checks the loaded model’s projection norms before enabling signed labels.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| A different app opens | Check the URL printed by the server. Try `./run.sh --port 18433`, then open port 18433. With SSH, check both ends of the tunnel. |
| `uv` or `npm` missing | Open a new shell after installation. Check `uv --version`, `node --version` and `npm --version`. Use Node 24. |
| Missing model or permission error | Verify `HF_HOME` is writable and consistent across runs. Check `NP_MODEL_DIR` points at the snapshot itself. On a connected host run `.venv/bin/python -m tools.download`. |
| Interrupted transfer or rate limit | Run the same online preparation command again. Completed tables and maps are verified and reused. Check the original error before retrying. |
| `no such module: fts5` | Use uv’s managed Python 3.12 build with SQLite FTS5, then resync dependencies. |
| CUDA error or out of memory | Check GPU availability with `nvidia-smi`. Stop other model copies you own. Shorten the output limit. Try `NP_DEVICE=cpu ./run.sh` or a prepared catalog with `NP_DTYPE=bfloat16` on supported hardware. |
| Slow CPU or fallback-kernel messages | The reference PyTorch path can run slowly. Confirm **Model details → Hardware**. Use a short limit such as 24 tokens for a first run. |
| Missing labels or lens tabs | Recheck `/api/model`. Stop the server and run `./run.sh --prepare-only` online in FP32. If a specific signed entry has no text, open the source evidence. Some labels are empty. |
| Controls are read-only | Check for **Sample**, an input token, a running job, or a QK/head record. For editing, run greedy, select an output decision and choose an MLP or OV channel. |
| Page looks old after a pull | Run `./run.sh --refresh` online, hard-reload the page and confirm the port. Offline startup uses the existing build. |
| Session expired | Generate again. Export before switching prompts or restarting the server. Sessions live in memory. |

Prompts, analyst questions and optional controls can appear in downloaded records, browser traces or screenshots. Review them before sharing. The launcher disables server access logs. Treat user content as private even on a local installation.
