import copy
import dataclasses
import json
from pathlib import Path
from timeit import default_timer as timer

import optuna
import pandas as pd
import torch

from src.model.gae import GraphAutoEncoder
from src.rules.evaluator import RuleEvaluator
from src.rules.extractor import RuleExtractor
from src.training.trainer import Trainer
from src.utils.config import Config


def _save_rules_output(evaluated_rules, averages, all_rules, run_dir, tag, config, save_full_rules=True):
    """Same convention as main.py's _save_rules_output(); duplicated here to avoid an import from the entry script.

    rules_<tag>.csv (every rule, uncapped -- HPO trials run with filter_rules=False, so this can reach
    multiple GB per trial) is only written when save_full_rules is True; run_<tag>.json (top 10 rules +
    averages) is always written.
    """
    if save_full_rules:
        rows = []
        for r in evaluated_rules:
            row = {'antecedent': str(r['antecedent']), 'consequent': str(r['consequent'])}
            for k in ('support', 'support_ant', 'confidence', 'lift', 'zhang', 'confidence_zhang', 'hop_distance_min', 'hop_distance_max'):
                if k in r:
                    row[k] = r[k]
            rows.append(row)
        rules_df = pd.DataFrame(rows)
        rules_df.to_csv(run_dir / f'rules_{tag}.csv', index=False)

    results = {
        'tag': tag,
        'config': dataclasses.asdict(config),
        'n_rules_total': len(all_rules),
        'n_rules_after_filter': len(evaluated_rules),
        'averages': averages,
        'top_rules': evaluated_rules[:10],
    }
    with open(run_dir / f'run_{tag}.json', 'w') as f:
        json.dump(results, f, indent=2)


def _sample_params(trial: optuna.Trial, base_config: Config) -> Config:
    """Sample one set of hyperparameters for a trial.

    Graph-level settings (n_bins, virtual_node_mode, etc.) are inherited unchanged
    from base_config because changing them would require rebuilding the dataset.
    """
    config = copy.deepcopy(base_config)

    # -- Model architecture --
    config.hidden_channels = trial.suggest_categorical('hidden_channels', [8, 16, 32, 64])
    config.latent_channels = trial.suggest_categorical('latent_channels', [2, 4, 8, 16])
    # categorical with wide spacing rather than suggest_int: adjacent depths (e.g. 5 vs 6) likely behave
    # similarly, so this trades that fine-grained resolution for broader coverage of genuinely different
    # depth regimes within a fixed trial budget, and extends the ceiling past the old suggest_int(5, 10) max
    config.num_layers = trial.suggest_categorical('num_layers', [5, 7, 9, 11])
    config.encoder_type = trial.suggest_categorical('encoder_type', ['sage', 'gat'])
    config.aggr = trial.suggest_categorical('aggr', ['sum', 'mean', 'max'])
    # 'batch' is excluded: BatchNorm's eval-mode running statistics are a poor fit for these
    # non-i.i.d., temporally autocorrelated graph batches and were observed to destabilize training
    config.norm_type = trial.suggest_categorical('norm_type', ['none', 'layer', 'graph', 'pair'])
    # gat_for_sensor_virtual has no effect when encoder_type='gat' (every edge already uses GATConv
    # in that case, see HeteroGNNEncoder); only sample it when it can actually change the model
    config.gat_for_sensor_virtual = (
        trial.suggest_categorical('gat_for_sensor_virtual', [True, False])
        if config.encoder_type == 'sage' else False
    )

    # -- Training --
    config.lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)     #sample on a log scale because orders of magnitude matter most
    config.batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])
    # categorical rather than suggest_int(2, 50): epochs is more of a ceiling that hpo_patience-based early
    # stopping already handles dynamically than a parameter needing fine precision, so fewer, spread-out
    # options free up trial budget for the other ~10 sampled parameters
    config.epochs = trial.suggest_categorical('epochs', [5, 10, 15, 25, 35, 50])  #TODO: check whether the best trial is at the edge case, else might need to increase
    config.masking_strategy = trial.suggest_categorical('masking_strategy', ['remove', 'all_bins'])
    config.mask_ratio = trial.suggest_float('mask_ratio', 0.7, 0.95) #TODO: check whether the best trial is at the edge case, else might need to increase

    # Override patience with the HPO-fixed value so each trial uses the same stopping criterion
    config.patience = base_config.hpo_patience

    return config


def _objective(
    trial: optuna.Trial,
    base_config: Config,
    dataset,
    device: torch.device,
    run_dir: Path,
) -> float:
    """Optuna objective: trains a model, extracts rules, returns the average of each rule's confidence × zhang.

    Val loss is stored as a user attribute for reference but is not the optimisation target.
    Returns 0.0 as a fallback when no rules are extracted.
    """
    config = _sample_params(trial, base_config)

    # Each trial gets its own subdirectory for its checkpoint and sampled config
    trial_dir = run_dir / f'trial_{trial.number:04d}'
    trial_dir.mkdir(parents=True, exist_ok=True)
    config.checkpoint_path = str(trial_dir / 'best_model.pt')

    with open(trial_dir / 'config.json', 'w') as f:
        json.dump(dataclasses.asdict(config), f, indent=2)

    torch.manual_seed(base_config.random_seed)
    torch.cuda.manual_seed_all(base_config.random_seed)

    sample = dataset[0]
    model = GraphAutoEncoder(config, sample.metadata(), dataset.gb)
    model.to(device)

    trainer = Trainer(model, dataset, config, device)
    t0 = timer()
    history = trainer.train()
    trial.set_user_attr('training_time_s', round(timer() - t0, 1))

    best_val_loss = min(history['val'])
    best_epoch = history['val'].index(best_val_loss) + 1
    trial.set_user_attr('best_val_loss', best_val_loss)
    trial.set_user_attr('best_epoch', best_epoch)

    # Load the best checkpoint — training ends at the last epoch but the saved
    # checkpoint is from the epoch with the lowest val loss
    checkpoint = torch.load(config.checkpoint_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Override extraction settings for HPO: evaluate all rules (no filter), skip hop distance computation
    config.filter_rules = False
    config.compute_hop_distance = False

    extractor = RuleExtractor(model, dataset.gb, dataset, config, device)
    t0 = timer()
    rules = extractor.extract()
    trial.set_user_attr('extraction_time_s', round(timer() - t0, 1))

    if not rules:
        trial.set_user_attr('n_rules', 0)
        trial.set_user_attr('avg_confidence', 0.0)
        trial.set_user_attr('avg_zhang', 0.0)
        trial.set_user_attr('avg_confidence_zhang', 0.0)
        _save_rules_output([], {}, rules, trial_dir, 'gae', config, save_full_rules=False)
        return 0.0

    evaluator = RuleEvaluator(dataset, config, device, split='train')
    t0 = timer()
    evaluated_rules, averages = evaluator.evaluate(rules)  # compute all metrics; confidence_zhang needs support_ant/con anyway
    trial.set_user_attr('evaluation_time_s', round(timer() - t0, 1))

    score = averages.get('confidence_zhang', 0.0)

    trial.set_user_attr('n_rules', len(rules))
    for metric, value in averages.items():
        trial.set_user_attr(f'avg_{metric}', value)

    _save_rules_output(evaluated_rules, averages, rules, trial_dir, 'gae', config, save_full_rules=False)

    return score


def run_hpo(
    base_config: Config,
    dataset,
    device: torch.device,
    run_dir: Path,
) -> 'optuna.Study':
    """Create (or resume) an Optuna study and run HPO for hpo_n_trials trials.

    Study metadata (params, objective values) is persisted in a SQLite database inside run_dir.
    Each trial subdirectory holds its checkpoint, config, and run_gae.json (not the full rules_gae.csv,
    which would hold every rule uncapped -- see _save_rules_output()'s save_full_rules), and a
    trials.csv summary (one row per trial, same as the Aerial/RuleNaps baselines' run_hpo()) is
    written on return.

    Note: SQLite works correctly for sequential execution (n_jobs=1).
    For parallel workers, switch storage to:
        JournalStorage(JournalFileStorage(str(run_dir / 'journal.log')))
    """
    db_path = run_dir / f'{base_config.hpo_study_name}.db'
    storage = f'sqlite:///{db_path}'

    # Suppress Optuna's per-trial log lines; we print our own summary instead
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    pruner = (
        optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)
        if base_config.hpo_enable_pruning
        else optuna.pruners.NopPruner()
    )

    study = optuna.create_study(
        study_name=base_config.hpo_study_name,
        storage=storage,
        direction='maximize',
        load_if_exists=True,  # resumes an existing study with the same name
        pruner=pruner,
    )

    def _log_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.value is None:
            return
        conf  = trial.user_attrs.get('avg_confidence', 0.0)
        zhang = trial.user_attrs.get('avg_zhang', 0.0)
        train_s = trial.user_attrs.get('training_time_s', float('nan'))
        extract_s = trial.user_attrs.get('extraction_time_s', float('nan'))
        eval_s = trial.user_attrs.get('evaluation_time_s', float('nan'))
        print(
            f"  Trial {trial.number:3d} | score={trial.value:.4f} "
            f"(avg conf={conf:.3f}, avg zhang={zhang:.3f}) "
            f"| rules={trial.user_attrs.get('n_rules', '?')} "
            f"| val_loss={trial.user_attrs.get('best_val_loss', float('nan')):.4f} "
            f"| train={train_s:.1f}s extract={extract_s:.1f}s eval={eval_s:.1f}s "
            f"| best={study.best_value:.4f} "
            f"| {trial.params}"
        )

    # only completed trials count, so a resumed study still reaches hpo_n_trials after failed trials
    n_remaining = base_config.hpo_n_trials - len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)))
    if n_remaining > 0:
        study.optimize(
            lambda trial: _objective(trial, base_config, dataset, device, run_dir),
            n_trials=n_remaining,
            callbacks=[_log_trial],
        )

    study.trials_dataframe().to_csv(run_dir / 'trials.csv', index=False)
    return study
