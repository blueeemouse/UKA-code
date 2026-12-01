# UKA: Unified Knowledge Arena

This repository contains the implementation and supplementary technical report for our evaluation of retrieval-augmented generation and language-model memory systems.

- [Technical report](TECHNICAL%20REPORT.pdf)
- [Code and existing documentation](code/README.md)
- [Environment notes](code/envs/README.md)
- [Method implementation notes](code/docs/method_notes/)

The `code/` directory contains benchmark loaders, method adapters, experiment configurations, runners, evaluation scripts, and tests. Third-party implementations are recorded as Git submodules at the revisions used by the integrated codebase.

After cloning the repository, initialize the third-party code as needed:

```bash
git submodule update --init --recursive
cd code
```

The project declares Python 3.10–3.11 and its core dependencies in `code/pyproject.toml`. Individual methods may require separate environments, services, datasets, models, or additional upstream code; see the environment and method notes for details. Experiment outputs, downloaded data, model weights, and workspace caches are not included.

This is an initial code release. Some experiment scripts still contain machine-specific paths, and the end-to-end reproduction instructions and dependencies are being checked. In particular, the InstructRAG instance runner refers to supporting files under `runs/` that are not included in this release.
