"""Run reproducible diagnostic experiments without changing the original pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from copytrading_sim.diagnostics.runner import run_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/diagnostic.yaml')
    parser.add_argument('--output', required=True, help='New run directory, not its parent')
    parser.add_argument('--resume', action='store_true', help='Reuse only completed cells with identical config')
    args = parser.parse_args()
    with Path(args.config).open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    # Small dense linear algebra runs faster and deterministically with one BLAS thread.
    # threadpoolctl is a transitive dependency of the already required scikit-learn.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        run_diagnostics(config, args.output, resume=args.resume)


if __name__ == '__main__':
    main()
