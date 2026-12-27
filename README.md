# Neural Playground

**Rewind a model’s answer, change one activation, and watch the next word change.**

Neural Playground is an interactive interpretability prototype for [Google AI Edge Gallery](https://developers.google.com/edge/gallery). It runs Qwen3.5-2B on a Python host and gives a desktop or phone browser access to real model internals. Type your own prompt, inspect a decision across 24 layers, then compare two continuations from the same prefix.

[Run locally](#quick-start) · [Illustrated field guide](docs/GUIDE.md) · [Setup and troubleshooting](docs/SETUP.md) · [Methods and evidence](docs/METHODS.md)

[![Neural Playground home with the prompt editor, guided examples and prompt comparison](docs/screenshots/guide-home.png)](docs/GUIDE.md#first-run)

## Quick start

Use Bash, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Node.js 24 with npm](https://nodejs.org/en/download). For interactive use, choose a Linux machine with a CUDA GPU. Allow about **30 GiB of free disk** for setup and caches. The reference runs use Python 3.12 and FP32 on an NVIDIA H200.

```bash
git clone https://github.com/FeijiangHan/neural-playground.git
cd neural-playground
./run.sh
```

Open **[http://127.0.0.1:18432](http://127.0.0.1:18432)** and wait for **Qwen3.5-2B · Ready**. Use **Ctrl+C** to stop the server. If the port is busy, run `./run.sh --port 18433` and open that port.

The first run downloads the pinned model, reference tables and fitted lens maps, builds the web app and indexes 196,608 editable channels. Allow several minutes or longer for setup. Inference needs no API key. The launcher verifies and reuses the prepared files. For a meeting, prepare online first and run offline on the same machine.

```bash
./run.sh --prepare-only
./run.sh --offline
```

See [the setup guide](docs/SETUP.md) for CPU and GPU options, [SSH and phone access](docs/SETUP.md#connect-to-a-remote-gpu), shared catalogs, development, tests and recovery. A connected browser sends prompts to the model host. The server binds to loopback by default and has no authentication.

## Three experiments to try first

| Focus | What to try | What to watch |
| --- | --- | --- |
| One decision | [Compare prompts → Lunch plans](docs/GUIDE.md#lunch-plans) | A reminder and a navigation request choose different apps. Can one channel switch Calendar to Maps? Does the same gain break a coffee reminder? |
| One mistake | [An extra r → Generate](docs/GUIDE.md#an-extra-r) | Compare the letters in `strawberrry` with the model’s list. Test all subsets of a proposed edit and check the **whole** regenerated count. |
| One gain | [Do you love me? → Debug](docs/GUIDE.md#one-gain-away) | Target “hate” after “I”, then return a single channel to 100%. In the illustrated run the reply became “I love you! 🌟”. |

| [Follow a token through four lenses](docs/GUIDE.md#compare-lenses) | [Locate the first wrong letter](docs/GUIDE.md#debug-an-answer) | [Test gains against a target](docs/GUIDE.md#steer-toward-a-word) |
| --- | --- | --- |
| [![Four layer readouts](docs/screenshots/lens-layers.png)](docs/GUIDE.md#compare-lenses) | [![Independent count and replay](docs/screenshots/guide-debug.png)](docs/GUIDE.md#debug-an-answer) | [![Measured target search](docs/screenshots/agent-steer.png)](docs/GUIDE.md#steer-toward-a-word) |

These are observations on selected prompts. Different hardware, precision, token boundaries and prefixes can change the results. The [guide](docs/GUIDE.md) includes unsuccessful edits and controls so you can tell what each experiment establishes.

## Two ways to explore

**Guide** starts with a question. Ask [why Qwen used a word](docs/GUIDE.md#read-an-answer), [test a pattern against two controls](docs/GUIDE.md#test-a-pattern) or [debug a mistake](docs/GUIDE.md#debug-an-answer). For open-ended questions you can supply a reference and see whether the model can reach it.

**Lab** puts the timeline, raw tokens and channel gains in your hands. [Pin a channel](docs/GUIDE.md#pin-and-replay), [find a fork](docs/GUIDE.md#find-a-fork), [edit up to four channels independently](docs/GUIDE.md#one-step-edit) or [ask Qwen](docs/GUIDE.md#ask-qwen) to investigate repetition, native thinking length and fictional character choices. [Save an experiment](docs/GUIDE.md#export-an-experiment) and [rerun the checks](docs/SETUP.md#verify-an-exported-experiment).

## What the app actually changes

A PyTorch hook scales selected projection inputs at one prediction position. The model recomputes the full next-token distribution. After the edit, all hooks are removed and ordinary generation continues. The original prompt, earlier generated IDs and weights remain unchanged. The app uses no scripted predictions, logit bias or prompt rewriting to simulate an intervention.

A reference label suggests a hypothesis. A layer lens offers an intermediate estimate. A measured branch establishes an effect for this prefix and these gains. [The methods guide](docs/METHODS.md) explains the difference, the controls and the limits of a causal claim.

## Repository map

| Path | Contents |
| --- | --- |
| [`playground/`](playground/) | Model adapter, projection hooks, searches, checks and FastAPI service |
| [`web/src/`](web/src/) | React and TypeScript views, presets and plots |
| [`tools/`](tools/) | Data preparation, diagnostic probes and experiment verification |
| [`tests/`](tests/) · [`web/tests/`](web/tests/) | Python tests and Playwright browser scenarios |
| [`docs/`](docs/) | Setup, illustrated usage, methods and third-party notices |

## Credits

This is an independent web prototype. Inference runs on the selected host. The repository does not include an Android runtime, model weights or precomputed experiment outputs.

The app uses [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), signed reference data from [Neuron Lens](https://neuron-lens.com/), fitted readouts from [Neuronpedia](https://huggingface.co/neuronpedia/jacobian-lens) and [Standard Logits](https://huggingface.co/stdlogits/rs-lenses-qwen3.5), and ideas from [Neuron Explorer](https://github.com/lyramakesmusic/neuron-explorer). See [catalog attribution](docs/licenses/Neuron-Lens.txt), [lens provenance](docs/licenses/Workspace-Lenses.txt) and [third-party notices](docs/licenses/).
