"""One-off feasibility/timing probe: run Aerial with max_antecedents=None (unbounded), reusing
already-tuned (max_antecedent_size=2) hyperparameters instead of sampling fresh ones via HPO,
since this only needs a timing/rule-count signal, not rule quality.

No hpo_max_rules cap is set on eval_config here (unlike run_hpo()'s HPO trials): the whole point
of this probe is to see the real rule count and evaluation cost under unbounded antecedent size,
so skipping evaluation above some threshold would hide exactly the information we're after.

Usage, from the project root (after export.py has produced transactions_train.parquet, or this
re-exports it automatically -- see export() call below):
    python -m baselines.aerial.probe_unbounded [--dataset-name ditec_wdn] [--data-root data]
"""
import argparse
import os
from pathlib import Path
from timeit import default_timer as timer

import torch

from baselines.aerial.experiment import run_experiment
from baselines.aerial.export import export
from baselines.aerial.optimize import _LAYER_DIMS_CHOICES
from src.utils.config import Config
from src.utils.dataset_factory import build_dataset

# Best params from the completed max_antecedent_size=2 Aerial HPO study on ditec_wdn (trial 21,
# confidence_zhang=0.4025) -- reused as-is rather than re-tuning for this unbounded probe.
BEST_PARAMS = {
    'layer_dims': 'medium',
    'lr': 0.00872699968506892,
    'epochs': 12,
    'batch_size': 64,
    'min_unmasked_features': 2,
    'max_unmasked_features': 4,
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Timing/feasibility probe: Aerial with unbounded max_antecedents')
    parser.add_argument('--dataset-name', default='ditec_wdn')
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--out-dir', default=None, help='default: <results_dir>/aerial/probe_unbounded')
    args = parser.parse_args()

    config = Config(dataset_name=args.dataset_name, data_dir=os.path.join(args.data_root, args.dataset_name))
    device = torch.device(config.device if config.device else ('cuda' if torch.cuda.is_available() else 'cpu'))

    dataset = build_dataset(config)  # (re)builds the processed dir if missing
    export(config, split='train')  # always re-export, so transactions match the current dataset.parquet

    train_params = {**BEST_PARAMS, 'layer_dims': _LAYER_DIMS_CHOICES[args.dataset_name][BEST_PARAMS['layer_dims']]}

    eval_config = Config(dataset_name=args.dataset_name, data_dir=os.path.join(args.data_root, args.dataset_name))
    eval_config.filter_rules = False

    out_dir = Path(args.out_dir or os.path.join(config.results_dir, 'aerial', 'probe_unbounded'))

    print(f"Running Aerial on {args.dataset_name} with max_antecedents=None (unbounded)...")
    print(f"train_params: {train_params}")

    start = timer()
    rules, averages, summary = run_experiment(
        config, train_params, rule_params={'max_antecedents': None}, run_dir=out_dir,
        dataset=dataset, device=device, eval_config=eval_config,
    )
    total_time = timer() - start

    print(f"\ntotal wall time: {total_time:.1f}s")
    print(f"runtime_training_s: {summary['runtime_training_s']}")
    print(f"n_rules: {len(rules)}")
    for k, v in averages.items():
        print(f"avg_{k}: {v}")
