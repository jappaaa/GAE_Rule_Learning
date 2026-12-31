import dataclasses
import json
from pathlib import Path
from timeit import default_timer as timer

import pandas as pd
import torch

from src.model.gae import GraphAutoEncoder
from src.rules.evaluator import RuleEvaluator
from src.rules.extractor import RuleExtractor
from src.training.trainer import Trainer
from src.utils.config import Config


def _save_rules_output(evaluated_rules, averages, all_rules, run_dir, tag, config, save_full_rules=True):
    """Same convention as main.py's _save_rules_output(); duplicated there to avoid an import from the entry script.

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


def run_experiment(
    config: Config,
    dataset,
    device: torch.device,
    run_dir: Path,
    tag: str = 'gae',
    save_full_rules: bool = True,
) -> tuple[list[dict], dict, dict]:
    """Train one GAE model, extract and evaluate rules. Returns (rules, averages, summary).

    run_dir must already exist; this writes config.json, the checkpoint, and run_<tag>.json
    (plus rules_<tag>.csv when save_full_rules is True) into it. config.random_seed controls
    model init/extraction stochasticity for this run -- callers that need a specific seed
    (e.g. the seeded experiments) should set it on config before calling. Any extraction/evaluation
    overrides (filter_rules, compute_hop_distance, ...) are also the caller's responsibility --
    this function just runs whatever config it's given.

    summary carries training_time_s/extraction_time_s/evaluation_time_s, best_val_loss,
    best_epoch, n_rules, and every avg_<metric> from the evaluator
    """
    run_dir = Path(run_dir)
    config.checkpoint_path = str(run_dir / 'best_model.pt')

    with open(run_dir / 'config.json', 'w') as f:
        json.dump(dataclasses.asdict(config), f, indent=2)

    torch.manual_seed(config.random_seed)
    torch.cuda.manual_seed_all(config.random_seed)

    sample = dataset[0]
    model = GraphAutoEncoder(config, sample.metadata(), dataset.gb)
    model.to(device)

    summary = {}

    trainer = Trainer(model, dataset, config, device)
    t0 = timer()
    history = trainer.train()
    summary['training_time_s'] = round(timer() - t0, 1)

    best_val_loss = min(history['val'])
    best_epoch = history['val'].index(best_val_loss) + 1
    summary['best_val_loss'] = best_val_loss
    summary['best_epoch'] = best_epoch

    # Load the best checkpoint -- training ends at the last epoch but the saved
    # checkpoint is from the epoch with the lowest val loss
    checkpoint = torch.load(config.checkpoint_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    extractor = RuleExtractor(model, dataset.gb, dataset, config, device)
    t0 = timer()
    rules = extractor.extract()
    summary['extraction_time_s'] = round(timer() - t0, 1)

    if not rules:
        summary['n_rules'] = 0
        summary['avg_confidence'] = 0.0
        summary['avg_zhang'] = 0.0
        summary['avg_confidence_zhang'] = 0.0
        _save_rules_output([], {}, rules, run_dir, tag, config, save_full_rules=False)
        return rules, {}, summary

    evaluator = RuleEvaluator(dataset, config, device, split='train')
    t0 = timer()
    evaluated_rules, averages = evaluator.evaluate(rules)
    summary['evaluation_time_s'] = round(timer() - t0, 1)

    summary['n_rules'] = len(rules)
    for metric, value in averages.items():
        summary[f'avg_{metric}'] = value

    _save_rules_output(evaluated_rules, averages, rules, run_dir, tag, config, save_full_rules=save_full_rules)

    return rules, averages, summary
