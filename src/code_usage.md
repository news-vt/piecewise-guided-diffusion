<h1 align="center">⚙️ Piecewise-Guided Diffusion — Code Usage Guide</h1>

<p align="center">
  <em>Run the project end-to-end on a new machine in minutes.<br>
  Clear commands · reproducible setups · zero hidden paths.</em>
</p>

<p align="center">
  <a href="../README.md">← Back to main README</a>
</p>

---

## 📑 Table of Contents

1. [Overview](#-1-overview)
2. [Repository Layout](#-2-repository-layout)
3. [Requirements](#-3-requirements)
4. [Setup on a New Machine](#-4-setup-on-a-new-machine)
5. [Running the Unified Script](#-5-running-the-unified-script)
6. [Example Commands](#-6-example-commands)
7. [How Input Images Are Selected](#-7-how-input-images-are-selected)
8. [Conditional Mode Notes](#-8-conditional-mode-notes)
9. [Quick Repro Checklist](#-9-quick-repro-checklist)
10. [Suggested First-Time Demo](#-10-suggested-first-time-demo)

---

## 🧭 1) Overview

This project solves **inverse problems** with diffusion models using a **piecewise guidance** strategy.
The unified entry point is **`src/main.py`**, and you select the task with two flags: `--problem` and `--model`.

### Supported problems

| Code   | Task                              |
|--------|-----------------------------------|
| `inp1` | Inpainting — center mask          |
| `inp2` | Inpainting — random mask          |
| `sr4`  | Super-resolution ×4               |
| `sr8`  | Super-resolution ×8               |

### Supported models

| Code     | Diffusion model                          | Checkpoint                       |
|----------|------------------------------------------|----------------------------------|
| `uncond` | Unconditional ImageNet diffusion         | `256x256_diffusion_uncond.pt`    |
| `cond`   | Class-conditional ImageNet diffusion     | `256x256_diffusion.pt`           |

---

## 🗂️ 2) Repository Layout

> 💡 **Tip:** Run all commands from inside `src/` unless explicitly noted otherwise.

| Path                                            | Purpose                                                   |
|-------------------------------------------------|-----------------------------------------------------------|
| `src/main.py`                                   | Unified runner for every task                             |
| `src/config/config.yaml`                        | Path & model configuration                                |
| `src/models/`                                   | Pretrained checkpoints (and optional `guided_diffusion/`) |
| `src/dataset/reference/dataset/`                | Input images                                              |
| `src/dataset/reference/info/label_tensor.pt`    | Class labels (used only with `--model cond`)              |
| `src/results/`                                  | Output reconstructions and timing logs                    |

---

## 🧰 3) Requirements

You need:

- A Python environment with the following packages:
  - `torch`, `torchvision`, `omegaconf`, `tqdm`
- Pretrained model checkpoints in `src/models/`
- Input images in `src/dataset/reference/dataset/`
- For conditional runs: `label_tensor.pt` in `src/dataset/reference/info/`

> ⚠️ **Note:** If your code depends on the OpenAI `guided_diffusion` package, make sure it is either importable in your environment or present at the path configured in `src/config/config.yaml`.

---

## 🛠️ 4) Setup on a New Machine

After cloning or copying the repo:

1. **Create and activate** your Python environment.
2. **Install dependencies.**
3. **Download the pretrained checkpoints** into `src/models/`. These are the standard ImageNet diffusion checkpoints released by OpenAI — get them from the [openai/guided-diffusion](https://github.com/openai/guided-diffusion#download-pre-trained-models) repo:
   - `256x256_diffusion_uncond.pt` → used with `--model uncond`
   - `256x256_diffusion.pt` → used with `--model cond`
4. **Place input images** in `src/dataset/reference/dataset/`.
5. **For conditional mode**, place `label_tensor.pt` in `src/dataset/reference/info/`.

Then enter the source folder:

```bash
cd src
```

> 💡 **Path-portable design:** all paths resolve relative to `src/`, not absolute system paths — so the repo works wherever you put it.

---

## 🚀 5) Running the Unified Script

### General form

```bash
python main.py --problem <inp1|inp2|sr4|sr8> \
               --model <uncond|cond> \
               [--t0 N] [--num-images N] [--input-dir PATH]
```

### Required arguments

| Flag         | Values                            | Description                       |
|--------------|-----------------------------------|-----------------------------------|
| `--problem`  | `inp1`, `inp2`, `sr4`, `sr8`      | Which inverse problem to solve    |
| `--model`    | `uncond`, `cond`                  | Which diffusion model to use      |

### Optional arguments

| Flag             | Default                       | Description                                                  |
|------------------|-------------------------------|--------------------------------------------------------------|
| `--t0`           | *(asks interactively)*        | Piecewise guidance threshold `T₀`                            |
| `--input-dir`    | `dataset/reference/dataset`   | Folder containing input images                               |
| `--num-images`   | all images in folder          | Process only the first `N` discovered images                 |

### Device behavior

| If available    | The script uses |
|-----------------|-----------------|
| CUDA GPU        | GPU (auto)      |
| No GPU          | CPU (fallback)  |

> 💡 **No GPU index needed** — the script picks CUDA automatically.

---

## 💡 6) Example Commands

### A) Demo run — one image, unconditional inpainting

```bash
cd src
python main.py --problem inp1 --model uncond --t0 200 --num-images 1
```

### B) Full folder run — SR ×4, conditional

```bash
cd src
python main.py --problem sr4 --model cond --t0 200
```

### C) Use a custom input folder

```bash
cd src
python main.py --problem inp2 --model uncond --t0 180 --input-dir /absolute/path/to/images
```

---

## 🖼️ 7) How Input Images Are Selected

The script automatically discovers files with these extensions:

```
.jpg   .jpeg   .png   .webp
```

**Sorting rule:**

1. Numeric names first, in numeric order — `1.jpg`, `2.jpg`, …, `10.jpg`
2. Then non-numeric names, alphabetically

**Outputs** are written with the same filename under:

| Model    | Output folder                                  |
|----------|------------------------------------------------|
| `uncond` | `src/results/class_uncond/T<T0>/<problem>/`    |
| `cond`   | `src/results/class_cond/T<T0>/<problem>/`      |

An `elapsed_time.txt` file is also created in that output folder.

---

## 🏷️ 8) Conditional Mode Notes

Conditional mode (`--model cond`) needs class labels:

- **File:** `src/dataset/reference/info/label_tensor.pt`
- The script matches labels to images **by sorted image order**.

> ⚠️ **Heads up:** If there are more images than available labels, the script raises an error telling you to add labels or reduce the image count.

---

## ✅ 9) Quick Repro Checklist

Before running, verify:

- [ ] You are in `src/`
- [ ] Checkpoints exist in `src/models/`
- [ ] Input images exist in `src/dataset/reference/dataset/` (or your custom folder)
- [ ] For `--model cond`, `src/dataset/reference/info/label_tensor.pt` exists
- [ ] Your Python environment has the required packages

Then run:

```bash
python main.py --problem inp1 --model uncond --t0 200
```

---

## ⭐ 10) Suggested First-Time Demo

For someone trying the repo for the first time:

1. Put one test image in `src/dataset/reference/dataset/` (for example `1.jpg`).
2. Run:

   ```bash
   cd src
   python main.py --problem inp1 --model uncond --t0 200 --num-images 1
   ```

3. Check the output in:

   ```
   src/results/class_uncond/T200/inp1/
   ```

After this works, add more images and/or switch to other problems and model types.

---

<p align="center">
  <a href="../README.md">← Back to main README</a>
</p>
