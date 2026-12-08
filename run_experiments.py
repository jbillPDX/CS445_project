#!/usr/bin/env python3
import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Iterable
import numpy as np
import data
import nn
import svm
#training set sizes (the professor said to use 5,000 to 20,000 for the svms)
SIZES = [5000, 10000, 20000]
TUNE_SEED = 1
FINAL_SEEDS = [1, 2, 3]
EPOCHS = 50
#settings to search for each method, replace with the lists from slack if they are different
GRIDS = {
    "nn": {"hidden": [20, 50, 100], "momentum": [0.0, 0.25, 0.5, 0.9]},
    "svm_linear": {"kernel": ["linear"], "C": [0.01, 0.03, 0.1, 0.3]},
    "svm_poly": {"kernel": ["poly"], "degree": [2, 3], "C": [0.1, 1, 10]},
    "svm_rbf": {"kernel": ["rbf"], "C": [1, 10, 100], "gamma_mult": [0.5, 1.0, 2.0]},
}
#the file that has fit, predict and describe for each method
MODULES = {"nn": nn, "svm_linear": svm, "svm_poly": svm, "svm_rbf": svm}
TUNING_FIELDS = ["dataset", "method", "size", "settings", "val_acc", "best_epoch", "fit_s"]
FINAL_FIELDS = [
    "dataset", "method", "size", "seed", "settings", "train_size", "test_acc",
    "best_epoch", "n_weights", "n_sv_unique", "fit_s",
]

#everything is saved in output_dir/dataset/
#  tuning.csv       one row for every setting tried (validation accuracy only)
#  final.csv        one row for every final model (test accuracy, time, model size)
#  test_labels.npy  the true test labels (written by the final stage)
#  final/           test_pred, train_idx and sv_idx (svms only) for every final model

def expand_grid(grid: dict[str, list]) -> list[dict]:
    #every combination of the values in a grid
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]

def settings_key(settings: dict) -> str:
    #settings as a string so they can be saved in a csv and compared later
    return json.dumps(settings, sort_keys=True)

def read_rows(filename: Path) -> list[dict[str, str]]:
    #read a results csv, an empty list if it does not exist yet
    if not filename.is_file():
        return []
    with filename.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))

def append_row(filename: Path, fieldnames: list[str], row: dict[str, object]) -> None:
    #add one row to a results csv
    new_file = not filename.is_file()
    with filename.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerow(row)

def setup_run(
    args: argparse.Namespace,
) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    #load the training images and make the validation split, the test files are not opened here
    output_dir = args.output_dir / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train = data.load_train(args.dataset, args.data_dir)
    pool_idx, validation_idx = data.make_split(y_train)
    return output_dir, X_train, y_train, pool_idx, validation_idx

def fit_model(
    method: str,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    settings: dict,
    seed: int,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
) -> tuple[object, float]:
    #fit one model and time it
    start = time.perf_counter()
    if method == "nn":
        #the network uses the validation images to pick its best epoch
        model = nn.fit(X_fit, y_fit, settings, X_val, y_val, seed, epochs)
    else:
        model = svm.fit(X_fit, y_fit, settings)
    return model, time.perf_counter() - start

def run_tune(args: argparse.Namespace) -> None:
    #try every setting in the grids and score each one on the validation set only
    output_dir, X_train, y_train, pool_idx, validation_idx = setup_run(args)
    X_val, y_val = X_train[validation_idx], y_train[validation_idx]

    tuning_path = output_dir / "tuning.csv"
    done = {
        (row["method"], int(row["size"]), row["settings"]) for row in read_rows(tuning_path)
    }
    for size in args.sizes:
        fit_idx = data.subset_indices(y_train, pool_idx, size, TUNE_SEED)
        X_fit, y_fit = X_train[fit_idx], y_train[fit_idx]
        for method in args.methods:
            print("\n" + "=" * 72)
            print(f"Tuning {method} on {args.dataset}: training examples={len(y_fit):,}")
            print("=" * 72, flush=True)

            for settings in expand_grid(GRIDS[method]):
                #skip settings that were already tried so the run can be restarted
                if (method, size, settings_key(settings)) in done:
                    continue

                model, fit_seconds = fit_model(
                    method, X_fit, y_fit, settings, TUNE_SEED, X_val, y_val, args.epochs
                )
                predictions = MODULES[method].predict(model, X_val)
                val_accuracy = float(np.mean(predictions == y_val))
                info = MODULES[method].describe(model)
                append_row(
                    tuning_path,
                    TUNING_FIELDS,
                    {
                        "dataset": args.dataset,
                        "method": method,
                        "size": size,
                        "settings": settings_key(settings),
                        "val_acc": f"{val_accuracy:.5f}",
                        "best_epoch": info.get("best_epoch", ""),
                        "fit_s": f"{fit_seconds:.1f}",
                    },
                )
                print(
                    f"  {settings_key(settings)}: "
                    f"validation accuracy={val_accuracy * 100:6.2f}% | "
                    f"fit time={fit_seconds:.1f}s",
                    flush=True,
                )
    print(f"\nSaved tuning results: {tuning_path}")

def best_settings(
    rows: list[dict[str, str]], dataset: str, method: str, size: int
) -> tuple[dict, float]:
    #the setting with the highest validation accuracy for this method and size
    expected = {settings_key(settings) for settings in expand_grid(GRIDS[method])}
    method_rows = [
        row for row in rows
        if row["dataset"] == dataset and row["method"] == method
        and int(row["size"]) == size and row["settings"] in expected
    ]
    #do not pick a winner from a grid that is not finished
    missing = expected - {row["settings"] for row in method_rows}
    if missing:
        raise ValueError(
            f"Tuning for {method} with {size} training examples is not finished: "
            f"{len(missing)} of {len(expected)} settings are missing. Run tune again first."
        )
    #max keeps the first one if there is a tie
    best_row = max(method_rows, key=lambda row: float(row["val_acc"]))
    return json.loads(best_row["settings"]), float(best_row["val_acc"])

def run_best(args: argparse.Namespace) -> None:
    #print the best settings found so far, nothing is run
    rows = read_rows(args.output_dir / args.dataset / "tuning.csv")
    for method in args.methods:
        for size in args.sizes:
            settings, val_accuracy = best_settings(rows, args.dataset, method, size)
            print(
                f"{method:12s} n={size:<6d} "
                f"validation accuracy={val_accuracy * 100:6.2f}%  {settings_key(settings)}"
            )

def run_final(args: argparse.Namespace) -> None:
    #retrain the best settings on every seed and score them on the test set (once)
    output_dir, X_train, y_train, pool_idx, validation_idx = setup_run(args)
    X_val, y_val = X_train[validation_idx], y_train[validation_idx]
    tuning_rows = read_rows(output_dir / "tuning.csv")
    #pick every winner before the test set is opened
    chosen: dict[tuple[str, int], dict] = {}
    for method in args.methods:
        for size in args.sizes:
            chosen[(method, size)] = best_settings(tuning_rows, args.dataset, method, size)[0]
    print("Opening the TEST set now (final stage only).", flush=True)
    X_test, y_test = data.load_test(args.dataset, args.data_dir)
    np.save(output_dir / "test_labels.npy", y_test)
    (output_dir / "final").mkdir(exist_ok=True)
    final_path = output_dir / "final.csv"
    done = {
        (row["method"], int(row["size"]), int(row["seed"])) for row in read_rows(final_path)
    }
    for method in args.methods:
        for size in args.sizes:
            settings = chosen[(method, size)]
            print("\n" + "=" * 72)
            print(f"Final runs for {method} on {args.dataset}: {settings_key(settings)}, "
                  f"training examples={size:,}")
            print("=" * 72, flush=True)
            for seed in FINAL_SEEDS:
                #skip runs that are already saved so the run can be restarted
                if (method, size, seed) in done:
                    continue
                fit_idx = data.subset_indices(y_train, pool_idx, size, seed)
                model, fit_seconds = fit_model(
                    method, X_train[fit_idx], y_train[fit_idx], settings, seed,
                    X_val, y_val, args.epochs,
                )
                predictions = MODULES[method].predict(model, X_test)
                test_accuracy = float(np.mean(predictions == y_test))
                info = MODULES[method].describe(model)
                #save the predictions and the rows that were used
                saved_arrays = {"test_pred": predictions, "train_idx": fit_idx}
                if "sv_local_idx" in info:
                    saved_arrays["sv_idx"] = fit_idx[info["sv_local_idx"]]
                np.savez_compressed(
                    output_dir / "final" / f"{method}_n{size}_seed{seed}.npz", **saved_arrays
                )

                append_row(
                    final_path,
                    FINAL_FIELDS,
                    {
                        "dataset": args.dataset,
                        "method": method,
                        "size": size,
                        "seed": seed,
                        "settings": settings_key(settings),
                        "train_size": len(fit_idx),
                        "test_acc": f"{test_accuracy:.5f}",
                        "best_epoch": info.get("best_epoch", ""),
                        "n_weights": info.get("n_weights", ""),
                        "n_sv_unique": info.get("n_sv_unique", ""),
                        "fit_s": f"{fit_seconds:.1f}",
                    },
                )
                print(
                    f"  seed {seed}: test accuracy={test_accuracy * 100:6.2f}% | "
                    f"fit time={fit_seconds:.1f}s",
                    flush=True,
                )
    print(f"\nSaved final results: {final_path}")

def parse_arguments(argv: Iterable[str] | None = None) -> argparse.Namespace:
    # parses commandline arguments using argparse
    parser = argparse.ArgumentParser(
        description="Run the network and svm comparison: tune on validation, look at the best "
        "settings, then run the final models on the test set (final is the only stage that "
        "opens the test files)."
    )
    parser.add_argument(
        "stage",
        choices=["tune", "best", "final"],
        help="tune: try every setting. best: print the winners. final: retrain winners and test.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["mnist", "fashion"],
        help="Which dataset to use.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Folder with the mnist csv files and the fashion gz files (default: data).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for the results files (default: results).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(GRIDS),
        default=list(GRIDS),
        help="Methods to run (default: all of them).",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=SIZES,
        help="Training set sizes (default: 5000 10000 20000).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Maximum number of network epochs (default: 50).",
    )
    return parser.parse_args(argv)

def main(argv: Iterable[str] | None = None) -> int:
    #run one stage of the experiments
    args = parse_arguments(argv)
    stages = {"tune": run_tune, "best": run_best, "final": run_final}
    try:
        stages[args.stage](args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0

if __name__ == "__main__":
    raise SystemExit(main())