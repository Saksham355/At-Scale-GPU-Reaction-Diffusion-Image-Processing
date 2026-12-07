# GPU Reaction-Diffusion Studio

This project simulates the Gray-Scott reaction-diffusion model and turns its
concentration field into images. The main implementation is a **Metal compute
shader** for macOS GPUs. A second implementation uses **PyTorch on CUDA** so the
same experiment can run in an NVIDIA GPU online IDE such as Google Colab. Both
paths expose command-line controls and write PNG images and CSV measurements.

The GPU does the numerical work: each thread updates one image cell from its
eight neighbors. The CPU is used to seed the field, save files, and provide a
reference calculation. The CUDA program **exits if no CUDA GPU is available**;
it does not silently claim a CPU run as GPU evidence.

## What the simulation computes

Each cell stores two concentrations, `U` and `V`. The model combines diffusion,
the reaction `U * V * V`, a feed rate, and a kill rate:

```text
next_U = U + dt * (Du * laplacian(U) - U*V*V + feed*(1-U))
next_V = V + dt * (Dv * laplacian(V) + U*V*V - (feed+kill)*V)
```

The Laplacian uses the center cell with weight `-1`, four direct neighbors
with weight `0.2`, and four diagonal neighbors with weight `0.05`. Edges wrap
around. The GPU and CPU alternate between two buffers so every cell in a step
reads the same previous state. `spots`, `stripes`, and `waves` change the feed
and kill rates; the other constants are `Du=0.16`, `Dv=0.08`, and `dt=1`.

## Files

| Path | Purpose |
| --- | --- |
| `src/main.mm` | Native Metal runner, CPU reference, PNG and CSV export, CLI |
| `shaders/gray_scott.metal` | GPU compute kernel |
| `cuda_torch.py` | CUDA runner for an NVIDIA GPU online IDE; NumPy CPU reference; batch input |
| `generate_inputs.py` | Recreate 24 independent 1024 × 1024 input images |
| `data/inputs/` | Included original synthetic input dataset |
| `Makefile` | Compile the Metal program |
| `run_demo.sh` | Run three 1024 × 1024 Metal GPU cases |
| `run_batch.sh` | Process all 24 large images in one Metal GPU execution |
| `run_benchmark.sh` | Run the same large case on CPU and Metal GPU |
| `artifacts/demo/` | Existing Metal execution logs, initial/final PNGs, metrics |
| `artifacts/batch-metal/` | Batch GPU log, 24-row manifest, and per-image outputs |
| `artifacts/benchmark/` | Existing CPU/GPU comparison logs and outputs |

## Batch image processing: 24 large inputs in one execution

This is the at-scale workflow. `data/inputs/` contains **24 distinct
1024 × 1024 PNGs**, created for this project by `generate_inputs.py`. Each is
loaded from disk as an independent image. Its grayscale brightness initializes
the V concentration (`V = 0.25 × brightness / 255`; `U = 1 - 2V`), then the GPU
runs the reaction-diffusion update. The batch runner processes all 24 files in
**one program execution**, saves an initial and final PNG plus metrics CSV for
each, and writes `manifest.csv` with one row per input.

To reproduce the **verified Metal** batch on a Mac:

```bash
make batch
# Equivalent: ./run_batch.sh
```

To run the **CUDA** batch in an NVIDIA GPU online IDE after installing the
dependencies below, run from the project root:

```bash
mkdir -p artifacts/batch-cuda
python cuda_torch.py --backend cuda --input-dir data/inputs --min-inputs 20 --steps 300 --sample-every 100 --preset stripes --output artifacts/batch-cuda --verify 2>&1 | tee artifacts/batch-cuda/run.log
```

In Colab, prefix each shell line with `!`. The batch command requires at
least 20 PNG or JPEG files by default; change the minimum with `--min-inputs`
for a small test. Use `--input-dir PATH` for your own dataset. In batch mode,
`--output` names a directory and image dimensions are read from each input,
so `--width` and `--height` apply only to the single-image mode. The included
images are original synthetic inputs, not GPU execution evidence; the log,
manifest, and processed outputs are the evidence.

The included `artifacts/batch-metal/run.log` documents one Apple M4 Max GPU
run of all **24 large images**, 300 steps each: **7,549,747,200 total cell
updates**. The sum of the per-image simulation times was **1.954 seconds**;
image loading and file writing are outside that timing. The CUDA batch path
still needs to be executed on an NVIDIA GPU in your online environment.

## Path A: Run in an NVIDIA GPU online IDE

Use this path if your online IDE offers an NVIDIA CUDA GPU. These instructions
use Google Colab as an example. Other online IDEs can run the same Python
commands in a terminal. A CPU-only online IDE cannot produce CUDA GPU proof.

1. **Enable a GPU.** In Colab, open a notebook and choose **Runtime → Change
   runtime type → GPU**. Run `!nvidia-smi` in a cell. If it does not show an
   NVIDIA GPU, change the runtime before proceeding. Colab GPU availability is
   subject to its current resource limits: <https://research.google.com/colaboratory/faq.html>.

2. **Move the code into the IDE.** Before the repository is public, upload
   `cuda_torch.py` using the Colab Files panel. After publishing the repository,
   you can instead run `!git clone YOUR_PUBLIC_REPOSITORY_URL` and change into
   its directory. Only the Python file is needed to run this path.

3. **Install dependencies if needed.** The Python code needs NumPy, Pillow,
   and a CUDA-enabled PyTorch build. In Colab, first check what is installed:

   ```python
   import torch, numpy, PIL
   print("PyTorch:", torch.__version__)
   print("CUDA available:", torch.cuda.is_available())
   print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
   ```

   If NumPy or Pillow is missing, run `!python -m pip install numpy pillow`.
   If PyTorch is missing or `CUDA available` is `False` despite an NVIDIA GPU,
   select **Linux → Pip → Python → your CUDA version** at the official
   [PyTorch installer](https://pytorch.org/get-started/locally/) and run its
   generated command. Use a Python version supported by that installer. Restart
   the runtime after changing PyTorch, then repeat the check above.

4. **Run a small verification case first.** In a Colab code cell, use `!` to
   execute the shell command:

   ```bash
   !python cuda_torch.py --backend cuda --verify --preset stripes --width 128 --height 128 --steps 50 --patches 4 --sample-every 10 --output artifacts/check
   ```

   Check that the output says `Backend: cuda`, names a GPU, and reports a
   CPU/CUDA maximum error below `0.0001`. It should create `check_initial.png`,
   `check_final.png`, and `check_metrics.csv` under `artifacts/`.

   For the independent image-processing assignment, run the **batch command
   above** next. It is the one that proves processing tens of separate large
   input images in a single execution. The three preset commands below are
   additional single-image experiments for the capstone presentation.

5. **Run three large cases and keep logs.** Execute each command in its own
   Colab cell (prefix with `!`) or in the IDE terminal (omit `!`):

   ```bash
   mkdir -p artifacts
   python cuda_torch.py --backend cuda --verify --preset spots --width 1024 --height 1024 --steps 1200 --seed 17 --patches 28 --sample-every 200 --output artifacts/spots 2>&1 | tee artifacts/spots.log
   python cuda_torch.py --backend cuda --preset stripes --width 1024 --height 1024 --steps 1200 --seed 31 --patches 28 --sample-every 200 --output artifacts/stripes 2>&1 | tee artifacts/stripes.log
   python cuda_torch.py --backend cuda --preset waves --width 1024 --height 1024 --steps 1200 --seed 47 --patches 28 --sample-every 200 --output artifacts/waves 2>&1 | tee artifacts/waves.log
   ```

   Each run updates 1,258,291,200 cells. The PNGs show the starting and final
   state; the CSV records how the `V` concentration changes every 200 steps.
   Keep the logs because they name the actual device and workload. The CUDA
   path has been checked with its CPU mode locally, but its CUDA run must be
   verified in your online GPU runtime.

6. **Download the outputs.** In a terminal or Colab cell, run
   `zip -r proof-of-execution.zip artifacts`. Download the ZIP from the IDE's
   file browser. In Colab you can also run:

   ```python
   from google.colab import files
   files.download("proof-of-execution.zip")
   ```

   Keep a copy outside the temporary online runtime before closing it.

## Path B: Run the native Metal version on macOS

Requirements: a Mac with a Metal-capable GPU and Apple Command Line Tools
(`clang++`, `make`). No Python packages or Xcode project are needed for this
path. From the repository root in Terminal:

```bash
make
./build/reaction_diffusion --help
./run_demo.sh
./run_batch.sh
./run_benchmark.sh
```

`make` compiles `src/main.mm`. The program reads and compiles
`shaders/gray_scott.metal` at runtime. `run_demo.sh` produces three large GPU
runs in `artifacts/demo/`; `run_batch.sh` processes all 24 input images in one
execution under `artifacts/batch-metal/`; `run_benchmark.sh` runs the same
stripes case on CPU and GPU in `artifacts/benchmark/`. To try a custom run:

```bash
./build/reaction_diffusion --backend gpu --preset stripes --width 512 --height 512 --steps 600 --seed 31 --patches 20 --sample-every 100 --verify --output artifacts/custom
```

The GPU executable must be run on a Mac with access to its Metal device. A
restricted sandbox can prevent device access even when the Mac has a GPU.

## Command-line options

| Option | Meaning | Default |
| --- | --- | --- |
| `--width N`, `--height N` | Image size; maximum 16 million pixels | `512`, `512` |
| `--steps N` | Number of simulation updates | `1000` |
| `--seed N` | Initial random seed | `17` |
| `--patches N` | Number of seeded squares | `20` |
| `--sample-every N` | CSV measurement interval | `100` |
| `--input-dir PATH` | Process all PNG/JPEG files in a directory in one run | Off |
| `--min-inputs N` | Required number of images in batch mode | `20` |
| `--preset NAME` | `spots`, `stripes`, or `waves` | `spots` |
| `--backend NAME` | Metal: `gpu`/`cpu`; Python: `cuda`/`cpu` | Metal `gpu`; Python `cuda` |
| `--output PATH` | Single mode: file prefix; batch mode: output directory | `artifacts/run` or `artifacts/cuda_run` |
| `--verify` | Compare a 64 × 64, 20-step GPU run with the CPU reference | Off |

An output prefix `artifacts/stripes` creates
`artifacts/stripes_initial.png`, `artifacts/stripes_final.png`, and
`artifacts/stripes_metrics.csv`. The CSV columns are `step`, `mean_v`, `max_v`,
and `active_fraction` (fraction of cells with `V > 0.1`). Redirect console
output to a `.log` file when saving execution proof.
Batch mode instead creates a `manifest.csv` and numbered per-image output
files inside the directory selected by `--output`.

## Existing verified Metal results

The included `artifacts/demo/` logs show three separate 1024 × 1024 GPU runs
on an Apple M4 Max. Each ran 1,200 steps and updated 1,258,291,200 cells.
The 64 × 64, 20-step CPU/GPU check reported a maximum absolute error of
`2.98023e-07`, below the `0.0001` threshold.

`artifacts/benchmark/` contains one matching large CPU and GPU workload:

| Backend | Device | Image | Steps | Simulation time |
| --- | --- | ---: | ---: | ---: |
| CPU | CPU reference | 1024 × 1024 | 1,200 | 3.009 s |
| GPU | Apple M4 Max | 1024 × 1024 | 1,200 | 0.281 s |

That one measured run was about **10.7× faster** on the GPU. These timings
include simulation setup and metric sampling, and exclude PNG/CSV writing.
They are a single-run observation, not a statistical performance study.
The final CPU and GPU PNGs for this case differ by at most one 8-bit color
level per channel.

## Prepare the course submission

1. Create a **public** GitHub, GitLab, or other accessible code repository.
   Copy this project's source, Makefile, shell scripts, README, and evidence
   into it. Keep `data/inputs/` and `artifacts/batch-metal/` committed for the
   independent project's dataset and batch proof. Also keep `artifacts/demo/`
   and `artifacts/benchmark/` for the capstone. Add your online CUDA outputs if
   you run that path. Do not add `build/` or `__pycache__/`.
2. Open the repository URL in a private browser window. Confirm that the
   README, code, and evidence can be viewed without logging in.
3. Upload a ZIP containing the execution evidence if the assignment form asks
   for a separate proof file. The existing PNG, CSV, and log files are the
   evidence; the ZIP is just a convenient container.
4. Write a short project description in your own words. Explain the Gray-Scott
   model, why a per-cell update fits a GPU, how you checked correctness, what
   the images and CSV show, and what surprised or challenged you. For the
   independent project, explicitly state that one GPU run processed 24
   separate 1024 × 1024 inputs. Use only results from runs you actually
   performed.
5. For the **capstone assignment**, record a **5–10 minute** presentation.
   A useful outline is: goal and
   application (1 minute); model and stencil (1 minute); GPU kernel and buffer
   swapping (2 minutes); live command and generated images (2 minutes);
   correctness, measured timing, limitations, and next steps (1–2 minutes).
   Upload it somewhere reviewers can open without requesting access and test
   its URL in a private browser window.
6. Enter the public repository URL, upload the proof ZIP, and paste the
   project description in the course submission form. Add the presentation
   URL for the capstone assignment.

The source and logs are provided as a starting point. Review the work and
describe your own online GPU run accurately; do not claim that the CUDA path
was verified until you run it on a CUDA device.
