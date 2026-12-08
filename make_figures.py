#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path
from typing import Iterable
import matplotlib
# Save figures to files without requiring an interactive display/window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import data
from nn import NUM_CLASSES, confusion_matrix_10, save_confusion_plot
from run_experiments import FINAL_SEEDS, read_rows

CLASS_NAMES = {
    "mnist": [str(digit) for digit in range(NUM_CLASSES)],
    "fashion": [
        "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
        "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
    ],
}

#same order and look for every figure
METHOD_NAMES = {
    "nn": "Neural network",
    "svm_linear": "Linear SVM (ours)",
    "svm_poly": "Polynomial SVM",
    "svm_rbf": "RBF SVM",
}
METHOD_COLORS = {"nn": "#257de0", "svm_linear": "#f47230", "svm_poly": "#00b894", "svm_rbf": "#f2a600"}
METHOD_MARKERS = {"nn": "o", "svm_linear": "s", "svm_poly": "^", "svm_rbf": "D"}

def values(rows: list[dict[str, str]], method: str, size: int, column: str) -> np.ndarray:
    #one column of the final results for a method and size, one value per seed
    return np.array(
        [float(row[column]) for row in rows
         if row["method"] == method and int(row["size"]) == size and row[column] != ""]
    )

def save_line_plot(
    sizes: list[int],
    lines: dict[str, tuple[list[float], list[float]]],
    filename: Path,
    title: str,
    ylabel: str,
    log_scale: bool = False,
) -> None:
    #one line for every method against the training set size, with error bars
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for method, (means, stds) in lines.items():
        ax.errorbar(
            sizes, means, yerr=stds, color=METHOD_COLORS[method], marker=METHOD_MARKERS[method],
            markersize=7, linewidth=2, capsize=3, label=METHOD_NAMES[method],
        )
    if log_scale:
        ax.set_yscale("log")
    ax.set(title=title, xlabel="Training examples", ylabel=ylabel, xticks=sizes)
    ax.set_xticklabels([f"{size:,}" for size in sizes])
    ax.grid(True, color="#e3e3e3", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.close(fig)

def save_support_vector_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    run: dict[str, np.ndarray],
    class_names: list[str],
    filename: Path,
    title: str,
    per_class: int = 5,
) -> None:
    #for every class: some support vectors (left) next to other training images (right)
    rng = np.random.default_rng(0)
    support_rows = run["sv_idx"]
    other_rows = np.setdiff1d(run["train_idx"], support_rows)

    fig, axes = plt.subplots(NUM_CLASSES, 2 * per_class, figsize=(2 * per_class, 1.05 * NUM_CLASSES))
    for digit in range(NUM_CLASSES):
        for half, rows in enumerate((support_rows, other_rows)):
            candidates = rows[y_train[rows] == digit]
            picked = rng.choice(candidates, size=min(per_class, len(candidates)), replace=False)
            for column in range(per_class):
                ax = axes[digit][half * per_class + column]
                ax.axis("off")
                if column < len(picked):
                    ax.imshow(X_train[picked[column]].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
        axes[digit][0].text(-0.15, 0.5, class_names[digit], transform=axes[digit][0].transAxes,
                            ha="right", va="center", fontsize=9)
    axes[0][per_class // 2].set_title("Support vectors", fontsize=11)
    axes[0][per_class + per_class // 2].set_title("Other training images", fontsize=11)
    fig.suptitle(title, fontsize=11)
    fig.subplots_adjust(top=0.93)
    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.close(fig)

def top_confusions(matrix: np.ndarray, count: int = 5) -> list[tuple[int, int, int]]:
    #the biggest off-diagonal entries: (true class, predicted class, number of images)
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    order = np.argsort(off_diagonal, axis=None)[::-1][:count]
    return [(int(i // NUM_CLASSES), int(i % NUM_CLASSES), int(off_diagonal.flat[i])) for i in order]

def write_notes(
    final_rows: list[dict[str, str]],
    methods: list[str],
    sizes: list[int],
    class_names: list[str],
    confusions: dict[str, list[tuple[int, int, int]]],
    filename: Path,
) -> None:
    #numbers for the write-up, everything here comes straight from the results files
    largest = sizes[-1]
    lines = [f"Mean +/- std over seeds {FINAL_SEEDS}", ""]
    lines.append("Test accuracy (%), training time and model size")
    lines.append(f"{'method':18s}{'size':>8s}{'test acc':>16s}{'fit s':>9s}{'weights':>10s}{'SVs':>8s}  settings (seed 1)")
    for method in methods:
        for size in sizes:
            test = 100 * values(final_rows, method, size, "test_acc")
            weights = values(final_rows, method, size, "n_weights")
            svs = values(final_rows, method, size, "n_sv_unique")
            settings = [row["settings"] for row in final_rows
                        if row["method"] == method and int(row["size"]) == size and row["seed"] == "1"]
            lines.append(
                f"{METHOD_NAMES[method]:18s}{size:>8,d}{test.mean():>9.2f} +/- {test.std(ddof=1):4.2f}"
                f"{values(final_rows, method, size, 'fit_s').mean():>9.1f}"
                f"{(f'{weights.mean():.0f}' if len(weights) else '-'):>10s}"
                f"{(f'{svs.mean():.0f}' if len(svs) else '-'):>8s}  {settings[0]}"
            )
    lines.append("")
    lines.append("Classes: " + ", ".join(f"{number} = {name}" for number, name in enumerate(class_names)))
    lines.append("")
    lines.append(f"Most confused pairs at {largest:,} training examples (images per seed)")
    for method, pairs in confusions.items():
        text = "; ".join(f"{class_names[a]} -> {class_names[b]}: {count / len(FINAL_SEEDS):.1f}"
                         for a, b, count in pairs)
        lines.append(f"  {METHOD_NAMES[method]}: {text}")
    lines.append("")
    lines.append(f"Support vectors versus weights at {largest:,} training examples")
    for method in methods:
        if method == "nn":
            weights = values(final_rows, method, largest, "n_weights").mean()
            lines.append(f"  {METHOD_NAMES[method]}: {weights:,.0f} weights (including biases)")
        else:
            svs = values(final_rows, method, largest, "n_sv_unique").mean()
            lines.append(f"  {METHOD_NAMES[method]}: {svs:,.0f} support vectors = {100 * svs / largest:.0f}% of the "
                         f"training images, {svs * 784:,.0f} stored pixel values")
    filename.write_text("\n".join(lines) + "\n", encoding="utf-8")

def make_figures(args: argparse.Namespace) -> None:
    #make the figures and the notes file for one dataset
    folder = args.results_dir / args.dataset
    final_rows = read_rows(folder / "final.csv")
    if not final_rows:
        raise ValueError(f"No final results in {folder}. Run the final stage first.")
    output_dir = args.output_dir / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    methods = [name for name in METHOD_NAMES if any(row["method"] == name for row in final_rows)]
    sizes = sorted({int(row["size"]) for row in final_rows})
    largest = sizes[-1]
    class_names = CLASS_NAMES[args.dataset]
    label = "MNIST" if args.dataset == "mnist" else "Fashion-MNIST"
    y_test = np.load(folder / "test_labels.npy")
    X_train, y_train = data.load_train(args.dataset, args.data_dir)

    #test accuracy and model size for every training size
    accuracy_lines = {}
    size_lines = {}
    for method in methods:
        test = [100 * values(final_rows, method, size, "test_acc") for size in sizes]
        accuracy_lines[method] = ([t.mean() for t in test], [t.std(ddof=1) for t in test])
        column = "n_weights" if method == "nn" else "n_sv_unique"
        counts = [values(final_rows, method, size, column) for size in sizes]
        size_lines[method] = ([c.mean() for c in counts], [c.std(ddof=1) for c in counts])
    save_line_plot(sizes, accuracy_lines, output_dir / "accuracy_vs_size.png",
                   f"{label}: test accuracy", "Test accuracy (%)")
    save_line_plot(sizes, size_lines, output_dir / "model_size.png",
                   f"{label}: network weights and SVM support vectors", "Count (log scale)", log_scale=True)
    #confusion matrices (summed over the seeds) and support vector images at the largest size
    confusions: dict[str, list[tuple[int, int, int]]] = {}
    for method in methods:
        total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for seed in FINAL_SEEDS:
            run = dict(np.load(folder / "final" / f"{method}_n{largest}_seed{seed}.npz"))
            total += confusion_matrix_10(y_test, run["test_pred"])
            if seed == FINAL_SEEDS[0] and "sv_idx" in run:
                save_support_vector_grid(
                    X_train, y_train, run, class_names, output_dir / f"support_vectors_{method}.png",
                    f"{label}: {METHOD_NAMES[method]}, {largest:,} training examples",
                )
        save_confusion_plot(
            total, output_dir / f"confusion_{method}.png",
            f"{label}: {METHOD_NAMES[method]}, {largest:,} training examples\n"
            f"test set, summed over {len(FINAL_SEEDS)} seeds",
        )
        confusions[method] = top_confusions(total)

    write_notes(final_rows, methods, sizes, class_names, confusions, output_dir / "notes.txt")
    print(f"Saved figures and notes: {output_dir}")

def parse_arguments(argv: Iterable[str] | None = None) -> argparse.Namespace:
    #parse commandline arguments using argparse
    parser = argparse.ArgumentParser(
        description="Make the figures and the notes file from the saved results (run after the final stage)."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["mnist", "fashion"],
        help="Which dataset to make figures for.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Folder with the mnist csv files and the fashion gz files (default: data).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory the runner saved its results in (default: results).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures"),
        help="Directory for the figures and notes (default: figures).",
    )
    return parser.parse_args(argv)

def main(argv: Iterable[str] | None = None) -> int:
    #make the figures
    args = parse_arguments(argv)
    try:
        make_figures(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())