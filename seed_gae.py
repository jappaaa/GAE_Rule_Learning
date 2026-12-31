"""Run GAE with one fixed set of hyperparameters across several seeds, for the final seeded quality experiment.
"""
import argparse
import copy
import json
import os
from pathlib import Path

import torch

from src.experiment import run_experiment
from src.utils.config import Config
from src.utils.dataset_factory import build_dataset

def main(args):
    seeds = list(range(args.n_seeds))
    with open(args.hpo_best_json) as f:
        best_params = json.load(f)['best_params']

    config = Config(dataset_name=args.dataset_name, data_dir=os.path.join(args.data_root, args.dataset_name))
    for key, value in best_params.items():
        setattr(config, key, value)
    # HPO forces patience to hpo_patience for every trial rather than sampling it, so it's not in
    # best_params -- reproducing the same stopping behaviour that produced the "best" result
    config.patience = config.hpo_patience
    # Final reporting settings: no filtering (same as HPO, for comparability across methods),
    # but hop distance on to be able to analyze the ruleset, unlike HPO where we only care about the confidence*Zhang
    config.filter_rules = False
    config.compute_hop_distance = True

    # to use GPU if available
    device = torch.device(config.device if config.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    # Global backend determinism settings — applied once for the whole process. No torch.manual_seed()
    # here: it would be immediately overwritten by run_experiment()'s own per-seed reseed before any
    # randomness is actually drawn, and dataset building doesn't use torch's RNG at all (the train/val
    # split intentionally uses its own random.Random(config.data_seed), independent of torch).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    print("Building dataset...")
    dataset = build_dataset(config)
    print(f"Dataset ready — {len(dataset)} graphs | {len(dataset.train_indices)} train / {len(dataset.val_indices)} val")

    seeded_dir = Path(config.results_dir) / 'gae' / 'seeded'
    print(f"Seeds: {seeds}")

    for seed in seeds:
        seed_config = copy.deepcopy(config)
        seed_config.random_seed = seed
        seed_dir = seeded_dir / f'seed_{seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Seed {seed} ===")
        rules, averages, summary = run_experiment(
            seed_config, dataset, device, seed_dir, tag='gae', save_full_rules=not args.no_save_full_rules,
        )
        print(
            f"  n_rules={summary.get('n_rules', '?')} "
            f"| avg_confidence_zhang={summary.get('avg_confidence_zhang', float('nan')):.4f} "
            f"| val_loss={summary.get('best_val_loss', float('nan')):.4f} "
            f"| train={summary.get('training_time_s', float('nan')):.1f}s "
            f"extract={summary.get('extraction_time_s', float('nan')):.1f}s "
            f"eval={summary.get('evaluation_time_s', float('nan')):.1f}s"
        )

    print(f"\nAll {len(seeds)} seeds complete — results under {seeded_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run GAE with its best HPO hyperparameters across multiple seeds')
    parser.add_argument('--dataset-name', default='leakdb', help='leakdb, ditec_wdn, or lbnl_b59 (see src/utils/dataset_factory.py)')
    parser.add_argument('--data-root', default='data', help="directory containing one subfolder per dataset (default: local 'data/'; pass the scratch path on Snellius)")
    parser.add_argument('--study-name', default='gae_confidence_zhang', help='only used to build the default --hpo-best-json path')
    parser.add_argument('--hpo-best-json', default=None,
                        help='path to an hpo_best.json-shaped file ({"best_params": {...}}); '
                             'default: results/<dataset-name>/gae/hpo/study_<study-name>/hpo_best.json')
    parser.add_argument('--no-save-full-rules', action='store_true',
                        help='skip writing rules_gae.csv for each seed (only run_gae.json)')
    parser.add_argument('--n-seeds', type=int, default=10,
                        help='number of seeds to run, 0..n-1 (default: 10, the count for the real seeded experiment)')
    args = parser.parse_args()

    if args.hpo_best_json is None:
        args.hpo_best_json = os.path.join('results', args.dataset_name, 'gae', 'hpo', f'study_{args.study_name}', 'hpo_best.json')

    main(args)
