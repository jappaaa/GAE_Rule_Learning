import torch

from src.data.graph_builder import GraphBuilder
from src.utils.config import Config

SUPPORTED_METRICS = {'support', 'confidence', 'lift', 'zhang', 'coverage', 'confidence_zhang'}


def annotate_hop_distances(rules: list[dict], gb: GraphBuilder) -> dict | None:
    """Add 'hop_distance_min' and 'hop_distance_max' to each rule in place.

    For multi-item antecedents, min is the distance from the closest antecedent and max
    from the furthest. For single-item antecedents both are equal. None for a rule means
    the consequent is unreachable from at least one antecedent via the physical topology.
    Returns the average min and max over rules with finite distances, or None if none exist.

    Assumes a single-item consequent (unlike RuleEvaluator.evaluate, which also accepts a list);
    pass compute_hop_distance=False for rules with an unsplit, multi-item consequent.
    """
    dist_map = gb.build_sensor_distance_map()
    for rule in rules:
        con_st, con_sname, _ = rule['consequent']
        con_idx = gb.sensor_idx[(con_st, con_sname)]
        dists = [
            dist_map[gb.sensor_idx[(st, sname)]].get(con_idx, float('inf'))
            for st, sname, _ in rule['antecedent']
        ]
        if any(d == float('inf') for d in dists):
            rule['hop_distance_min'] = None
            rule['hop_distance_max'] = None
        else:
            rule['hop_distance_min'] = int(min(dists))
            rule['hop_distance_max'] = int(max(dists))
    finite = [r for r in rules if r['hop_distance_min'] is not None]
    if not finite:
        return None
    return {
        'avg_min': round(sum(r['hop_distance_min'] for r in finite) / len(finite), 4),
        'avg_max': round(sum(r['hop_distance_max'] for r in finite) / len(finite), 4),
    }


class RuleEvaluator:
    def __init__(self, dataset, config: Config, device: torch.device, split: str = 'train'):
        """split selects which rows of dataset.tensor to evaluate against: 'train' (default) evaluates rules on
        exactly the rows they were mined from, keeping 'val' free for a held-out signal (e.g. RuleNaps'
        validation loss) elsewhere instead of mixing it into this comparison. 'all' evaluates on every row.
        """
        if split not in ('train', 'val', 'all'):
            raise ValueError(f"split must be one of 'train', 'val', 'all', got {split!r}")
        self.config = config
        self.device = device
        self.item_to_col = {item: col for col, item in enumerate(dataset.items)}
        row_indices = {'train': dataset.train_indices, 'val': dataset.val_indices, 'all': None}[split]
        tensor = dataset.tensor if row_indices is None else dataset.tensor[row_indices]
        self.transactions = tensor.to(device).float()  # (n_transactions, n_items)

    def _consequent_cols(self, consequent) -> list[int]:
        """Column index(es) of a rule's consequent: a single item tuple, or a list of items (unsplit, multi-item
        consequent) treated as a conjunction, same as the antecedent. support/confidence/lift/zhang already treat
        antecedent and consequent columns identically, so this is the only place that needs to know the difference.
        """
        if isinstance(consequent[0], (tuple, list)):
            return [self.item_to_col[tuple(i)] for i in consequent]
        return [self.item_to_col[tuple(consequent)]]

    def evaluate(self, rules: list[dict], metrics: list[str] = None,
                 min_support: float = None, min_confidence: float = None) -> tuple[list[dict], dict]:
        if metrics is None:
            metrics = list(SUPPORTED_METRICS)
        unknown = set(metrics) - SUPPORTED_METRICS
        if unknown:
            raise ValueError(f"Unknown metrics: {unknown}. Supported: {SUPPORTED_METRICS}")

        # A trial that extracts an excessive number of rules is as degenerate as one with none: the chunked
        # matmul below costs O(n_rules), so skip it rather than let one trial burn hours (see hpo_max_rules).
        if self.config.hpo_max_rules is not None and len(rules) > self.config.hpo_max_rules:
            return rules, {}

        # One Python pass to extract column indices per rule — avoids building three large
        # (n_rules, n_items) mask tensors upfront, which would be gigabytes for millions of rules
        ant_cols  = [[self.item_to_col[tuple(i)] for i in r['antecedent']] for r in rules]
        con_cols  = [self._consequent_cols(r['consequent']) for r in rules]
        full_cols = [a + c for a, c in zip(ant_cols, con_cols)]

        averages = {}
        support_full = support_ant = support_con = confidence = None

        # support_full is an input to every other metric
        if metrics:
            support_full, _ = self._compute_support(full_cols, chunk_size=self.config.evaluation_batch_size)
            averages['support'] = round(support_full.mean().item(), 4)
            for rule, v in zip(rules, support_full.tolist()):
                rule['support'] = round(v, 4)

        needs_confidence = 'confidence' in metrics or 'lift' in metrics or 'zhang' in metrics or 'confidence_zhang' in metrics
        needs_zhang = 'zhang' in metrics or 'confidence_zhang' in metrics

        if needs_confidence or 'coverage' in metrics:
            support_ant, covered = self._compute_support(
                ant_cols, chunk_size=self.config.evaluation_batch_size, track_coverage='coverage' in metrics)
            averages['support_ant'] = round(support_ant.mean().item(), 4)
            for rule, v in zip(rules, support_ant.tolist()):
                rule['support_ant'] = round(v, 4)
            if 'coverage' in metrics:
                averages['coverage'] = round(covered.float().mean().item(), 4)
            if needs_confidence:
                confidence = self._compute_confidence(support_full, support_ant)
                averages['confidence'] = round(confidence.mean().item(), 4)
                for rule, v in zip(rules, confidence.tolist()):
                    rule['confidence'] = round(v, 4)

        if 'lift' in metrics or needs_zhang:
            support_con, _ = self._compute_support(con_cols, chunk_size=self.config.evaluation_batch_size)

        if 'lift' in metrics:
            lift = self._compute_lift(confidence, support_con)
            averages['lift'] = round(lift.mean().item(), 4)
            for rule, v in zip(rules, lift.tolist()):
                rule['lift'] = round(v, 4)

        if needs_zhang:
            zhang = self._compute_zhang(support_full, support_ant, support_con)
            averages['zhang'] = round(zhang.mean().item(), 4)
            for rule, v in zip(rules, zhang.tolist()):
                rule['zhang'] = round(v, 4)

        if 'confidence_zhang' in metrics:
            # per-rule product, then averaged — not avg(confidence) * avg(zhang): that would only need the
            # two averages above and could score well even if no single rule is good on both axes at once
            confidence_zhang = confidence * zhang
            averages['confidence_zhang'] = round(confidence_zhang.mean().item(), 4)
            for rule, v in zip(rules, confidence_zhang.tolist()):
                rule['confidence_zhang'] = round(v, 4)

        if self.config.filter_rules:
            rules = self._filter(rules, metrics,
                                 min_support=min_support, min_confidence=min_confidence)
        rules.sort(key=lambda r: r.get('confidence', r.get('support', 0)), reverse=True)
        return rules, averages

    def _build_masks(self, rule_cols_chunk: list[list[int]]) -> torch.Tensor:
        """Build a (chunk_size, n_items) bool mask for one chunk of rules.

        Index lists are assembled on CPU first, then written to the GPU tensor in a
        single scatter op (m[row_idx, col_idx] = True). This replaces one GPU write
        per rule item with one GPU write per chunk, reducing kernel launches from
        chunk_size × items_per_rule down to 1.
        """
        c = len(rule_cols_chunk)
        n_items = self.transactions.shape[1]

        row_idx, col_idx = [], []

        # For each rule in the chunk obtain the index combinations per item, i.e. row x col 
        for i, cols in enumerate(rule_cols_chunk):
            row_idx.extend([i] * len(cols))  # creates [i, i , i ....]
            col_idx.extend(cols)

        # prevent small GPU writes by assigning True once for entire chunk.
        m = torch.zeros(c, n_items, dtype=torch.bool, device=self.device)
        m[row_idx, col_idx] = True
        return m

    def _compute_support(self, rule_cols: list[list[int]], chunk_size: int = 512, track_coverage: bool = False):
        """Compute support for each rule via chunked matmul.

        Processing all rules at once would require an O(n_test × n_rules) float tensor —
        infeasible at millions of rules. Chunking keeps peak memory at O(n_test × chunk_size)
        while retaining fully vectorised matmul within each chunk.

        When track_coverage=True, accumulates a (n_test,) bool vector via logical_or_ across
        chunks — O(n_test) memory — indicating which transactions are covered by at least one
        rule. Returns (support, covered); covered is None when track_coverage=False.
        """
        n_test = self.transactions.shape[0]
        parts = []
        covered = torch.zeros(n_test, dtype=torch.bool, device=self.device) if track_coverage else None

        for start in range(0, len(rule_cols), chunk_size):
            m = self._build_masks(rule_cols[start:start + chunk_size])
            counts    = self.transactions @ m.float().T     # (n_test, c)
            required  = m.float().sum(dim=1)     # (c,)
            satisfied = counts == required        # (n_test, c) bool
            if track_coverage:
                covered.logical_or_(satisfied.any(dim=1))
            parts.append(satisfied.float().mean(dim=0))  # (c,)

        return torch.cat(parts), covered          # (n_rules,), (n_test,) or None

    def _compute_confidence(self, support_full: torch.Tensor, support_ant: torch.Tensor) -> torch.Tensor:
        # avoid division by zero for antecedents that never appear in test data
        return torch.where(support_ant > 0, support_full / support_ant, torch.zeros_like(support_full))

    def _compute_lift(self, confidence: torch.Tensor, support_con: torch.Tensor) -> torch.Tensor:
        return torch.where(support_con > 0, confidence / support_con, torch.zeros_like(confidence))

    def _compute_zhang(self, support_full: torch.Tensor, support_ant: torch.Tensor, support_con: torch.Tensor) -> torch.Tensor:
        numerator = support_full - support_ant * support_con
        denom = torch.max(
            support_full * (1 - support_ant),
            support_ant * (support_con - support_full),
        )
        return torch.where(denom > 0, numerator / denom, torch.zeros_like(numerator))

    def _filter(self, results: list[dict], metrics: list[str],
                min_support: float = None, min_confidence: float = None) -> list[dict]:
        ms = min_support if min_support is not None else self.config.min_support
        mc = min_confidence if min_confidence is not None else self.config.min_confidence
        filtered = []
        for r in results:
            if 'support' in metrics and r.get('support', 1) < ms:
                continue
            if 'confidence' in metrics and r.get('confidence', 1) < mc:
                continue
            filtered.append(r)
        return filtered
