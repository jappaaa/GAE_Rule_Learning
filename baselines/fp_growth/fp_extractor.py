from timeit import default_timer as timer

import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from tqdm import tqdm

from src.utils.config import Config


class FPExtractor:
    """Extract association rules from the transaction tensor using FP-growth.

    Produces rules in the same format as RuleExtractor so they can be passed
    directly to RuleEvaluator: each rule is a dict with
        'antecedent': list of (sensor_type, sensor_name, bin_idx) tuples
        'consequent': (sensor_type, sensor_name, bin_idx) tuple
    """

    def __init__(self, dataset, config: Config):
        self.dataset = dataset
        self.config = config

    def extract(self) -> tuple[list[dict], dict]:
        """Mine rules and return (rules, timings).

        runtime_total_s is mining + rule generation only, matching train_aerial.py's runtime_total_s =
        training + rule extraction: the core algorithm cost. runtime_setup_s (building the boolean
        transaction frame) and runtime_filtering_s (enforcing the project's rule-format constraints) are
        tracked separately since neither is part of the algorithm itself -- GAE/Aerial need no equivalent
        of either, their generation already produces constraint-satisfying rules directly.
        """
        items = self.dataset.items  # list of (st, sname, bin_idx)

        # mine from the train split only, matching every other method (GAE/RuleNaps/Aerial train only on
        # train rows); otherwise FP-growth would be the only method whose rules are shaped by val data too
        train_df = self.dataset.df[self.dataset.df['split'] == 'train']

        # mlxtend fpgrowth expects a bool DataFrame; column names are used as item labels.
        # Item columns always have a "signal;raw_id;bin_idx" shape (contain a semicolon);
        # metadata columns (scenario/scenario_id/time_id/split/label, which differ per
        # dataset) never do -- this identifies item columns without hardcoding which
        # metadata columns a given dataset happens to have.
        item_cols = [c for c in self.dataset.df.columns if ';' in c]
        bool_df = train_df[item_cols].astype(bool)

        # None means unbounded (same sentinel as RuleNaps' max_antecedent_size, see convert.py); mlxtend's own
        # "no limit" value for max_len is also None, so no +1 offset applies in that case
        max_len = None if self.config.max_antecedent_size is None else self.config.max_antecedent_size + 1
        print(f"  Mining frequent itemsets (min_support={self.config.min_support_fp}, max_len={max_len})...")   # max antecedents + 1 to also accomodate the consequent
        t0 = timer()
        freq_sets = fpgrowth(bool_df, min_support=self.config.min_support_fp, use_colnames=True, max_len=max_len)
        mining_time = timer() - t0
        print(f"  Found {len(freq_sets)} frequent itemsets in {mining_time:.1f}s")

        if freq_sets.empty:
            timings = {
                'runtime_mining_s': round(mining_time, 1),
                'runtime_rule_generation_s': 0.0,
                'runtime_filtering_s': 0.0,
                'runtime_total_s': round(mining_time, 1),
            }
            return [], timings

        print(f"  Generating association rules (min_confidence={self.config.min_confidence_fp})...")
        t0 = timer()
        raw_rules = association_rules(freq_sets, metric='confidence', min_threshold=self.config.min_confidence_fp, num_itemsets=len(freq_sets))
        rule_generation_time = timer() - t0
        print(f"  Generated {len(raw_rules)} raw rules in {rule_generation_time:.1f}s")

        print("  Filtering and converting rules...")
        t0 = timer()
        # map column names back to item tuples -- computed once, not per rule row (this used to be
        # rebuilt from scratch inside the loop below, which was tolerable at LeakDB's 980 items but
        # became an O(n_rules * n_items) bottleneck at DiTEC-WDN's 24254, hanging for tens of minutes)
        col_to_item = {c: item for c, item in zip(item_cols, items)}
        rules = []
        for _, row in tqdm(raw_rules.iterrows(), total=len(raw_rules), desc="  Rules"):
            ant_cols = list(row['antecedents'])
            con_cols = list(row['consequents'])

            # require exactly one consequent item
            if len(con_cols) != 1:
                continue

            # enforce max_antecedent_size (None means unbounded, so every antecedent size passes)
            if self.config.max_antecedent_size is not None and len(ant_cols) > self.config.max_antecedent_size:
                continue

            antecedent = [col_to_item[c] for c in ant_cols]
            consequent = col_to_item[con_cols[0]]

            # the following two checks should both be redundant because FP-growth would only extract patterns/rules observed in the data,
            # impossible ones are not in the data and can therefore not be extracted.

            # reject antecedents where the same sensor appears with two different bins
            sensors_seen = set()
            valid = True
            for (st, sname, _) in antecedent:
                if (st, sname) in sensors_seen:
                    valid = False
                    break
                sensors_seen.add((st, sname))
            if not valid:
                continue

            # antecedent sensor must not be the same as consequent sensor
            con_sensor = (consequent[0], consequent[1])
            if con_sensor in sensors_seen:
                continue

            rules.append({'antecedent': antecedent, 'consequent': consequent})

        filtering_time = timer() - t0
        timings = {
            'runtime_mining_s': round(mining_time, 1),
            'runtime_rule_generation_s': round(rule_generation_time, 1),
            'runtime_filtering_s': round(filtering_time, 1),
            'runtime_total_s': round(mining_time + rule_generation_time, 1),
        }
        return rules, timings
