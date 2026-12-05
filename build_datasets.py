import argparse
import os
import sys

from src.utils.config import Config
from src.utils.dataset_factory import build_dataset

DATASET_NAMES = ["leakdb", "ditec_wdn", "lbnl_b59"]


def main():
    parser = argparse.ArgumentParser(description="Build and cache the processed graph datasets.")
    parser.add_argument("--data-root", required=True, help="Directory containing one raw/<dataset_name> subfolder per dataset; processed caches are written alongside them.")
    args = parser.parse_args()

    failures = []
    for dataset_name in DATASET_NAMES:
        print(f"=== Building {dataset_name} ===", flush=True)
        config = Config(dataset_name=dataset_name, data_dir=os.path.join(args.data_root, dataset_name))
        try:
            build_dataset(config)
            print(f"[OK] {dataset_name}", flush=True)
        except Exception as e:
            print(f"[FAILED] {dataset_name}: {e}", flush=True)
            failures.append(dataset_name)

    if failures:
        print(f"\n{len(failures)}/{len(DATASET_NAMES)} dataset(s) failed: {failures}", flush=True)
        sys.exit(1)
    print(f"\nAll {len(DATASET_NAMES)} datasets built successfully.", flush=True)


if __name__ == "__main__":
    main()
