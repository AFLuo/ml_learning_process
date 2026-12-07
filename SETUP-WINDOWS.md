# Moving this project to a Windows machine (RTX 5080)

Git carries the **repository**. It does not carry the virtualenv, the dataset, your
SSH key, or the DSH configuration. This file is the checklist for the rest.

## What travels, and what doesn't

| item | via git? | action on Windows |
|---|---|---|
| code, tests, docs, figures, `STATUS.md`, `AGENTS.md`, `PLAN.md` | **yes** | `git clone` |
| `.venv/` | no | rebuild (a macOS venv cannot run on Windows) |
| `w1/cnn/data/` (CIFAR-10, 170 MB) | no — gitignored | re-download or copy |
| `.tools/` (matplotlib cache, pip cache) | no | not needed |
| SSH key | no | generate a **new** one, add to GitHub |
| `~/.dsh/AGENTS.md` (global rules: LaTeX, `/gup`) | no | copy by hand |
| DSH plugins (e.g. `dsh-latex`) | no | reinstall per profile |

## 1. SSH key for GitHub (PowerShell)

```powershell
ssh-keygen -t ed25519 -C "afluo-windows" -f "$env:USERPROFILE\.ssh\id_ed25519_github"
Get-Content "$env:USERPROFILE\.ssh\id_ed25519_github.pub" | Set-Clipboard
```

Paste the clipboard into GitHub → **Settings → SSH and GPG keys → New SSH key**.

Then tell git which key to use, in `%USERPROFILE%\.ssh\config`:

```
Host github.com
  HostName github.com
  User git
  IdentityFile ~/.ssh/id_ed25519_github
  IdentitiesOnly yes
```

Check: `ssh -T git@github.com` should answer *"Hi AFLuo! You've successfully
authenticated"*.

## 2. Clone

```powershell
cd $env:USERPROFILE\Desktop
git clone git@github.com:AFLuo/ml_learning_process.git
cd ml_learning_process
```

The repository now contains `.gitattributes` with `* text=auto eol=lf`, so Windows
will not dirty every file with CRLF conversions.

## 3. Python and the CUDA build

Install Python 3.12 (python.org or `winget install Python.Python.3.12`), then:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
```

**The 5080 is Blackwell (compute capability 12.0), which needs CUDA 12.8+ wheels.**
Older `cu121` wheels install fine but fail at runtime with *"no kernel image is
available"*.

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib pytest pymupdf
```

Verify — expect `True` and `(12, 0)`:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
```

If `torch.cuda.is_available()` is `False`, check the NVIDIA driver version first
(Settings → System → Display → Graphics, or `nvidia-smi`), then the wheel variant.

## 4. Dataset

Either re-download:

```powershell
python -c "import torchvision; torchvision.datasets.CIFAR10('w1/cnn/data', train=True, download=True)"
```

or copy `w1/cnn/data/` from the Mac — it is just two files and runs anywhere.

## 5. DSH configuration (not in git)

- **Global rules.** They live in a separate repo, `github.com/AFLuo/dsh-agents`.
  Clone it and run the installer — the file must end up at
  `%USERPROFILE%\.dsh\AGENTS.md`, which a clone alone does not do:

  ```powershell
  git clone git@github.com:AFLuo/dsh-agents.git $env:USERPROFILE\dsh-agents
  cd $env:USERPROFILE\dsh-agents
  .\install.ps1
  ```

  Verified on Windows 2026-12-07 (installed file hash matches the repo copy). If
  the execution policy blocks the script, run
  `powershell -ExecutionPolicy Bypass -File .\install.ps1` — that needs no
  permanent policy change. The file is what makes sessions render equations as
  LaTeX and understand `/gup`; without it, only the workspace `AGENTS.md` (in this
  clone) applies. To update it later: `git pull` in `dsh-agents`, then
  `.\install.ps1` again.
- **Plugins.** If chat LaTeX rendering matters, reinstall the plugin in the
  Windows profile:

  ```powershell
  dsh plugin list
  dsh plugin add github:sbvan/dsh-latex --profile desktop
  ```

- The workspace `AGENTS.md` and `STATUS.md` come with the clone, so a new session
  reads the handoff automatically.

## 6. Optional: TeX for figures

Figures build without TeX: the scripts fall back to matplotlib mathtext. Installing
MiKTeX or TeX Live switches them to real LaTeX text automatically (they use
`usetex` when `latex` is on `PATH`); `dvipng` should be on `PATH` too.

## 7. Verify the transfer

```powershell
python -m pytest w1 -q                              # expect 42 passed
python w1\cnn\train.py --model lenet --epochs 1     # expect device: cuda
```

`w1/cnn/train.py` selects `cuda` first, then `mps`, then `cpu`, so the 5080 is used
without any flags.

## Gotchas

- **Do not copy `.venv`.** Rebuild it; the binaries and paths are platform-specific.
- **Path separators.** PowerShell accepts `w1/cnn/train.py`, but backslashes are the
  native form. The `.sh` build scripts need Git Bash or WSL; nothing in the Python
  workflow requires them.
- **Speed expectations.** The 5080 should turn a 5-epoch LeNet run from ~24 s into a
  few seconds, and make 20-epoch ablations practical — which is exactly what the
  Day 5 caveats in `w1/cnn/benchmarks.md` said was missing.
- **Keep `w1/cnn/data/` out of git.** It is already ignored; do not force-add it.
