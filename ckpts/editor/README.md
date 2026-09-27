# Editor checkpoints

Editor checkpoint files are distributed through Git LFS. Install Git LFS using either your
system package manager or conda-forge.

On Ubuntu or Debian:

```bash
sudo apt update
sudo apt install git-lfs
```

Alternatively, install it from conda-forge in your active Conda environment:

```bash
conda install -c conda-forge git-lfs
```

Initialize Git LFS for your user account:

```bash
git lfs install
```

After cloning the repository, change to the project root—the `MORSE` directory containing
`README.md` and `pyproject.toml`—and download the Editor checkpoint files:

```bash
git clone https://github.com/jjjabcd/MORSE.git
cd MORSE
git lfs pull --include="ckpts/editor/**/*.pt"
```

Run `git lfs pull` from the project root so that Git LFS can use this repository's Git metadata
and `.gitattributes` rules.

The Editor training code and training data are not publicly available. For further information,
please contact the authors at `rlawlsgurjh@gmail.com`.
