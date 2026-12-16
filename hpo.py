import argparse
import json
import os
from pathlib import Path

import optuna
import torch

from src.hpo.optimize import run_hpo
from src.utils.config import Config
from src.utils.dataset_factory import build_dataset


def main(args):
    # ------------------------------------------------------------------ config
    config = Config(
        dataset_name=args.dataset_name,
        data_dir=os.path.join(args.data_root, args.dataset_name),
        hpo_study_name=args.study_name,
        hpo_n_trials=args.n_trials,
    )
    # Set other graph-level params here (these are fixed across all trials because
    # changing them would require rebuilding the dataset) e.g.:
    #   config.n_bins            = 9
    #   config.virtual_node_mode = 'type_interconnected'
    #   config.onehot_bin_features = False
    #   ...
    #
    # Set other HPO params here e.g.:
    #   config.hpo_patience      = 10
    #   config.hpo_enable_pruning = False

    # ------------------------------------------------------------------ device
    device = torch.device(config.device if config.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    # Global reproducibility settings — applied once for the whole process
    torch.manual_seed(config.random_seed)
    torch.cuda.manual_seed_all(config.random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    # ----------------------------------------------------------------- dataset
    # Built once here and shared across all trials — no rebuild per trial needed
    # because HPO only varies model/training params, not graph construction params
    print("Building dataset...")
    dataset = build_dataset(config)
    print(f"Dataset ready — {len(dataset)} graphs | {len(dataset.train_indices)} train / {len(dataset.val_indices)} val")

    # ----------------------------------------------------------------- run dir
    run_dir = Path(config.results_dir) / 'gae' / 'hpo' / f"study_{config.hpo_study_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run_dir}")
    print(f"Study: '{config.hpo_study_name}' | {config.hpo_n_trials} trials | patience={config.hpo_patience}")
    print(f"Note: checkpoints/best_model.pt will be overwritten by each trial during HPO\n")

    # --------------------------------------------------------------------- hpo
    study = run_hpo(config, dataset, device, run_dir)

    # ----------------------------------------------------------------- results
    if not study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
        print("\nNo completed trial found")
        return

    best = study.best_trial
    print(f"\nHPO complete — best trial #{best.number}: score={best.value:.4f} "
          f"(conf={best.user_attrs.get('avg_confidence', 0.0):.3f} "
          f"× zhang={best.user_attrs.get('avg_zhang', 0.0):.3f})")
    print(f"  rules={best.user_attrs.get('n_rules', '?')} "
          f"| val_loss={best.user_attrs.get('best_val_loss', float('nan')):.4f} "
          f"| best_epoch={best.user_attrs.get('best_epoch', '?')}")
    print("Best params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")

    # same shape as the Aerial/RuleNaps baselines' hpo_best.json: dump best.user_attrs wholesale
    # (includes avg_confidence_zhang, avg_support, avg_lift, avg_coverage, etc., not just the subset
    # printed above) rather than hand-picking fields, so no metric silently goes missing from the file
    best_result = {
        'best_trial': best.number,
        'best_value': best.value,
        'best_params': best.params,
        'best_user_attrs': best.user_attrs,
    }
    out_path = run_dir / 'hpo_best.json'
    with open(out_path, 'w') as f:
        json.dump(best_result, f, indent=2)
    print(f"\nBest params saved to {out_path}")
    print("Copy best_params into Config in main.py to run the full pipeline with the best configuration.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run GAE hyperparameter optimization with Optuna')
    parser.add_argument('--dataset-name', default='leakdb', help='leakdb, ditec_wdn, or lbnl_b59 (see src/utils/dataset_factory.py)')
    parser.add_argument('--data-root', default='data', help="directory containing one subfolder per dataset (default: local 'data/'; pass the scratch path on Snellius)")
    parser.add_argument('--study-name', default='gae_hpo', help='Optuna study name; reuse a name to resume')
    parser.add_argument('--n-trials', type=int, default=25, help='total number of trials (default: 25)')
    main(parser.parse_args())
