# ChronoVCR

ChronoVCR is a research implementation for trajectory-constrained
prediction of biological states under incomplete temporal observations.

## Repository structure

- `src/chronovcr/`: core model and computational modules.
- `scripts/`: dataset-specific experiments, evaluation and analysis.
- `configs/`: experiment configurations.
- `data/`: location for user-provided datasets.
- `results/`: documented experimental outputs.
- `figures/`: manuscript figures.

## Installation

Create and activate a Python environment compatible with the
dependencies specified in `pyproject.toml`.

Install the core package from the repository root:

```bash
python -m pip install -e .
```

For optional biological analysis dependencies:

```bash
python -m pip install -e ".[analysis]"
```

## Data availability

Experimental datasets are not automatically distributed with this
repository. Refer to the corresponding dataset documentation and
original publications for access conditions.

## Reproducibility

Experiment-specific commands, configurations and evaluation
protocols should be documented alongside the corresponding scripts.

## Citation

Please cite the associated ChronoVCR publication when using this
software. Bibliographic information will be added after publication.

## License

The repository license has not yet been finalized. Check the
repository license file before redistribution.
