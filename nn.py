#!/usr/bin/env python3

import argparse
import csv
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

# Save figures to files without requiring an interactive display/window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


NUM_INPUTS = 28 * 28
NUM_CLASSES = 10
TARGET_LOW = np.float32(0.1)
TARGET_HIGH = np.float32(0.9)


@dataclass(frozen=True)
class ExperimentConfig:
  #config for a given experiment
    hidden_units: int
    momentum: float
    train_fraction: float = 1.0

  #name with hyperparameters
    @property
    def key(self) -> str:
        return (
            f"hidden_units__{self.hidden_units}_momentum_{self.momentum:.2f}_"
            f"fraction_{self.train_fraction:.2f}"
        ).replace(".", "p")

  #more verbose name and parameters for charts
    @property
    def description(self) -> str:
        return f"{self.hidden_units} hidden units / momentum {self.momentum:g}"


class TwoLayerNeuralNetwork:
    def __init__(
        self,
        hidden_units: int,
        learning_rate: float = 0.1,
        momentum: float = 0.9,
        seed: int = 42,
    ) -> None:

        self.hidden_units = int(hidden_units)
        self.learning_rate = np.float32(learning_rate)
        self.momentum = np.float32(momentum)

        rng = np.random.default_rng(seed)
        #initialize every weight in (-0.05, 0.05).
        self.weights_input_hidden = rng.uniform(
            -0.05, 0.05, size=(NUM_INPUTS + 1, self.hidden_units)
        ).astype(np.float32)
        self.weights_hidden_output = rng.uniform(
            -0.05, 0.05, size=(self.hidden_units + 1, NUM_CLASSES)
        ).astype(np.float32)

        #initialize velocities
        self.velocity_input_hidden = np.zeros_like(self.weights_input_hidden)
        self.velocity_hidden_output = np.zeros_like(self.weights_hidden_output)

        #initialize inputs and outputs
        self._gradient_input_hidden = np.empty_like(self.weights_input_hidden)
        self._gradient_hidden_output = np.empty_like(self.weights_hidden_output)

    @staticmethod
    def sigmoid(values: np.ndarray) -> np.ndarray:
        #calculate sigmoid
        clipped = np.clip(values, -60.0, 60.0)
        return np.float32(1.0) / (np.float32(1.0) + np.exp(-clipped))

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        #process a step for a hidden layer
        #apply weights, then sigmoid to get the output
        hidden_net = x @ self.weights_input_hidden[:-1] + self.weights_input_hidden[-1]
        hidden = self.sigmoid(hidden_net)

        output_net = (
            hidden @ self.weights_hidden_output[:-1]
            + self.weights_hidden_output[-1]
        )
        output = self.sigmoid(output_net)
        return hidden, output

    def train_one(self, x: np.ndarray, label: int) -> None:
      #process the hidden later
        hidden, output = self.forward(x)

        target = np.full(NUM_CLASSES, TARGET_LOW, dtype=np.float32)
        target[label] = TARGET_HIGH

        # Output delta includes the derivative of the sigmoid activation.
        output_delta = (target - output) * output * (np.float32(1.0) - output)

        # Calculate hidden deltas
        hidden_delta = (
            (self.weights_hidden_output[:-1] @ output_delta)
            * hidden
            * (np.float32(1.0) - hidden)
        )

        # Gradient for hidden-to-output weights.
        np.multiply(
            hidden[:, np.newaxis],
            output_delta[np.newaxis, :],
            out=self._gradient_hidden_output[:-1],
        )
        self._gradient_hidden_output[-1] = output_delta

        # Gradient for input-to-hidden weights.
        np.multiply(
            x[:, np.newaxis],
            hidden_delta[np.newaxis, :],
            out=self._gradient_input_hidden[:-1],
        )
        self._gradient_input_hidden[-1] = hidden_delta

        # Momentum SGD. Scale gradients in-place.
        self._gradient_hidden_output *= self.learning_rate
        self.velocity_hidden_output *= self.momentum
        self.velocity_hidden_output += self._gradient_hidden_output
        self.weights_hidden_output += self.velocity_hidden_output

        self._gradient_input_hidden *= self.learning_rate
        self.velocity_input_hidden *= self.momentum
        self.velocity_input_hidden += self._gradient_input_hidden
        self.weights_input_hidden += self.velocity_input_hidden

    def train_epoch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator,
        progress_every: int = 5000,
    ) -> None:
        #train for an epoch, changing weights after each example
        order = rng.permutation(len(y))
        total = len(order)

        for position, example_index in enumerate(order, start=1):
            self.train_one(X[example_index], int(y[example_index]))
            if progress_every > 0 and position % progress_every == 0:
                print(f"      updated {position:,}/{total:,} examples", flush=True)

    def predict_proba(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        #Return the 10 output activations for every input example.

        outputs = np.empty((len(X), NUM_CLASSES), dtype=np.float32)
        for start in range(0, len(X), batch_size):
            end = min(start + batch_size, len(X))
            batch = X[start:end]
            hidden = self.sigmoid(
                batch @ self.weights_input_hidden[:-1]
                + self.weights_input_hidden[-1]
            )
            outputs[start:end] = self.sigmoid(
                hidden @ self.weights_hidden_output[:-1]
                + self.weights_hidden_output[-1]
            )
        return outputs

    def predict(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        return np.argmax(self.predict_proba(X, batch_size=batch_size), axis=1)

    def accuracy(
        self, X: np.ndarray, y: np.ndarray, batch_size: int = 1024
    ) -> float:
        predictions = self.predict(X, batch_size=batch_size)
        return float(np.mean(predictions == y))

def load_mnist_csv(filename: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(filename).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found")

    # Open and load a CSV
    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.reader(csv_file)
        first_record = None
        for record in reader:
            if record and any(field.strip() for field in record):
                first_record = record
                break

    if first_record is None:
        raise ValueError(f"CSV file is empty: {path}")

    try:
        raw = np.loadtxt(
            path,
            delimiter=",",
            dtype=np.float32,
            ndmin=2,
            encoding="utf-8-sig",
        )
    except Exception as exc:
        raise ValueError(f"Could not parse numeric CSV data in {path}: {exc}") from exc

    if raw.size == 0:
        raise ValueError(f"No numeric rows found in CSV file: {path}")
    if raw.ndim != 2 or raw.shape[1] != NUM_INPUTS + 1:
        actual_columns = raw.shape[1] if raw.ndim == 2 else "unknown"
        raise ValueError(
            f"{path} has {actual_columns} columns; expected 785 columns "
            "(label + 784 pixels). The label must be the first column."
        )
    if not np.isfinite(raw).all():
        raise ValueError(f"CSV contains NaN or infinite values: {path}")

    raw_labels = raw[:, 0]
    rounded_labels = np.rint(raw_labels)
    if not np.allclose(raw_labels, rounded_labels):
        raise ValueError(f"Labels in {path} must be integers from 0 through 9.")
    #find the labels
    y = rounded_labels.astype(np.int64)
    if np.any((y < 0) | (y >= NUM_CLASSES)):
        bad = np.unique(y[(y < 0) | (y >= NUM_CLASSES)])
        raise ValueError(
            f"Labels in {path} must be in 0..9; found out-of-range labels {bad}."
        )

    raw_pixels = raw[:, 1:]
    pixel_min = float(np.min(raw_pixels))
    pixel_max = float(np.max(raw_pixels))
    if pixel_min < 0.0 or pixel_max > 255.0:
        raise ValueError(
            f"Pixel values in {path} must be between 0 and 255; observed "
            f"minimum={pixel_min:g}, maximum={pixel_max:g}."
        )

    # Copy the pixel block to make it contiguous, then scale 0..255 to 0..1
    X = np.ascontiguousarray(raw_pixels / np.float32(255.0), dtype=np.float32)
    del raw

    print(
        f"Loaded {len(y):,} examples from {path} "
        f"(pixels scaled to [0, 1]; pixel range before scaling: "
        f"{pixel_min:g}..{pixel_max:g}).",
        flush=True,
    )
    return X, y


def stratified_subset(
    X: np.ndarray,
    y: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
  #select a stratified subset for the purposes of repeatability
    if not 0.0 < fraction <= 1.0:
        raise ValueError("Training fraction must be in the interval (0, 1].")
    if fraction == 1.0:
        return X, y

    selected: list[np.ndarray] = []
    for digit in range(NUM_CLASSES):
        digit_indices = np.flatnonzero(y == digit)
        if len(digit_indices) == 0:
            raise ValueError(
                f"Cannot make a class-stratified subset: training data has no "
                f"examples for digit {digit}."
            )
        count = max(1, int(round(len(digit_indices) * fraction)))
        count = min(count, len(digit_indices))
        selected.append(rng.choice(digit_indices, size=count, replace=False))

    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return X[indices], y[indices]


def confusion_matrix_10(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    #make a confusion matrix
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(matrix, (y_true.astype(int), y_pred.astype(int)), 1)
    return matrix


def save_confusion_plot(matrix: np.ndarray, filename: Path, title: str) -> None:
    #save the confusion matrix
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Number of examples")
    ax.set(
        title=title,
        xlabel="Predicted digit",
        ylabel="True digit",
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
    )
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")

    # print cell counts so the confusion matrix is readable without relying on
    # color intensity alone. Use a contrasting text color for dark cells.
    threshold = float(matrix.max()) / 2.0 if matrix.size else 0.0
    for row in range(NUM_CLASSES):
        for column in range(NUM_CLASSES):
            value = int(matrix[row, column])
            ax.text(
                column,
                row,
                f"{value}",
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_history(history: list[dict[str, float | int]], filename: Path) -> None:
    # append to a history csv file for inspection
    with filename.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["epoch", "training_accuracy", "test_accuracy"]
        )
        writer.writeheader()
        writer.writerows(history)


def train_configuration(
    config: ExperimentConfig,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    seed: int,
    output_dir: Path,
    evaluation_batch_size: int,
    progress_every: int,
) -> dict[str, object]:
    # train a configuration with the same seed and permutations for consistancy
    seed_sequence = np.random.SeedSequence(
        [seed, config.hidden_units, int(round(config.momentum * 1000)),
         int(round(config.train_fraction * 1000))]
    )
    child_sequences = seed_sequence.spawn(3)
    subset_rng = np.random.default_rng(child_sequences[0])
    weight_seed = int(child_sequences[1].generate_state(1, dtype=np.uint32)[0])
    shuffle_rng = np.random.default_rng(child_sequences[2])

    X_fit, y_fit = stratified_subset(
        X_train, y_train, config.train_fraction, subset_rng
    )
    print("\n" + "=" * 72)
    print(
        f"Training {config.key}: hidden={config.hidden_units}, "
        f"learning rate=0.1, momentum={config.momentum:g}, "
        f"training examples={len(y_fit):,}/{len(y_train):,}, epochs={epochs}"
    )
    print("=" * 72, flush=True)

    model = TwoLayerNeuralNetwork(
        hidden_units=config.hidden_units,
        learning_rate=0.1,
        momentum=config.momentum,
        seed=weight_seed,
    )
    history: list[dict[str, float | int]] = []
    history_path = output_dir / f"history_{config.key}.csv"
    model_path = output_dir / f"model_{config.key}.npz"

    #epoch 0 is without any training at all.
    initial_train_accuracy = model.accuracy(
        X_fit, y_fit, batch_size=evaluation_batch_size
    )
    initial_test_accuracy = model.accuracy(
        X_test, y_test, batch_size=evaluation_batch_size
    )
    history.append(
        {
            "epoch": 0,
            "training_accuracy": initial_train_accuracy,
            "test_accuracy": initial_test_accuracy,
        }
    )
    write_history(history, history_path)
    print(
        f"  Epoch 00 (random weights, before training): "
        f"training accuracy={initial_train_accuracy * 100:6.2f}% | "
        f"test accuracy={initial_test_accuracy * 100:6.2f}%",
        flush=True,
    )

    #train an epoch
    for epoch in range(1, epochs + 1):
        print(f"  Epoch {epoch:02d}/{epochs}", flush=True)
        model.train_epoch(
            X_fit, y_fit, shuffle_rng, progress_every=progress_every
        )
        train_accuracy = model.accuracy(X_fit, y_fit, batch_size=evaluation_batch_size)
        test_accuracy = model.accuracy(X_test, y_test, batch_size=evaluation_batch_size)
        history.append(
            {
                "epoch": epoch,
                "training_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
            }
        )
        write_history(history, history_path)
        print(
            f"    training accuracy={train_accuracy * 100:6.2f}% | "
            f"test accuracy={test_accuracy * 100:6.2f}%",
            flush=True,
        )

    #save the final learned weights
    test_predictions = model.predict(X_test, batch_size=evaluation_batch_size)
    matrix = confusion_matrix_10(y_test, test_predictions)
    confusion_path = output_dir / f"confusion_{config.key}.png"
    save_confusion_plot(
        matrix,
        confusion_path,
        title=f"Test confusion matrix: {config.description}\n"
              f"hidden={config.hidden_units}, momentum={config.momentum:g}, "
              f"train fraction={config.train_fraction:g}",
    )

    final_train_accuracy = float(history[-1]["training_accuracy"])
    final_test_accuracy = float(history[-1]["test_accuracy"])
    best_epoch_row = max(history, key=lambda row: float(row["test_accuracy"]))

    print(f"  Saved history: {history_path}")
    print(f"  Saved model: {model_path}")
    print(f"  Saved confusion matrix: {confusion_path}")

    return {
        "config": config,
        "history": history,
        "matrix": matrix,
        "final_train_accuracy": final_train_accuracy,
        "final_test_accuracy": final_test_accuracy,
        "best_test_accuracy": float(best_epoch_row["test_accuracy"]),
        "best_test_epoch": int(best_epoch_row["epoch"]),
        "fit_examples": len(y_fit),
        "test_predictions": test_predictions,
    }


def experiment_definitions() -> dict[str, list[ExperimentConfig]]:
    
    experiment_1 = [
        ExperimentConfig(hidden_units=20, momentum=0.9, train_fraction=1.0),
        ExperimentConfig(hidden_units=50, momentum=0.9, train_fraction=1.0),
        ExperimentConfig(hidden_units=100, momentum=0.9, train_fraction=1.0),
    ]

    experiment_2 = [
        ExperimentConfig(hidden_units=100, momentum=0.0, train_fraction=1.0),
        ExperimentConfig(hidden_units=100, momentum=0.25, train_fraction=1.0),
        ExperimentConfig(hidden_units=100, momentum=0.5, train_fraction=1.0),
        ExperimentConfig(hidden_units=100, momentum=0.9, train_fraction=1.0),
    ]

    experiment_3 = [
        ExperimentConfig(hidden_units=100, momentum=0.9, train_fraction=0.25),
        ExperimentConfig(hidden_units=100, momentum=0.9, train_fraction=0.5),
    ]
    return {"1": experiment_1, "2": experiment_2, "3": experiment_3}


def save_accuracy_plot(
    experiment_name: str,
    configurations: list[ExperimentConfig],
    results_by_key: dict[str, dict[str, object]],
    output_path: Path,
) -> None:
  #plot accuracy
    fig, ax = plt.subplots(figsize=(11, 7))

    for config in configurations:
        result = results_by_key[config.key]
        history = result["history"]
        assert isinstance(history, list)
        epochs = [int(row["epoch"]) for row in history]
        train_accuracy = [100.0 * float(row["training_accuracy"]) for row in history]
        test_accuracy = [100.0 * float(row["test_accuracy"]) for row in history]

        # use one color for each configuration; solid means training and dashed
        # means test
        line = ax.plot(
            epochs,
            train_accuracy,
            linestyle="-",
            linewidth=2,
            label=f"{plot_label(experiment_name, config)} - training",
        )[0]
        ax.plot(
            epochs,
            test_accuracy,
            linestyle="--",
            linewidth=2,
            color=line.get_color(),
            label=f"{plot_label(experiment_name, config)} - test",
        )

    ax.set_title(f"{experiment_name}: training and test accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(80, 100)
    last_epoch = max(epochs) if epochs else 1
    #include epoch 0 on the x-axis so the random-weight baseline is visible
    ax.set_xlim(0, last_epoch + 0.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved accuracy plot: {output_path}")


def plot_label(experiment_name: str, config: ExperimentConfig) -> str:
    """Make compact plot labels that emphasize the parameter being varied."""
    if experiment_name.startswith("Experiment 1"):
        return f"{config.hidden_units} hidden units"
    if experiment_name.startswith("Experiment 2"):
        return f"momentum {config.momentum:g}"
    if config.train_fraction == 0.25:
        return "25% of training data"
    if config.train_fraction == 0.5:
        return "50% of training data"
    return f"{100 * config.train_fraction:g}% of training data"

# The 3 functions that follow (fit, predict, and describe) are for run_experiments to call and are also in svm.py to ensure both methods are trained and scored the same way. 
def fit(
    x: np.ndarray,
    y: np.ndarray,
    settings: dict,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    epochs: int,
    ) -> TwoLayerNeuralNetwork:
    # trains the netwrok and keeps the weights from the epoch with the best validation accuracy
    hidden_units = int(settings["hidden"])
    momentum = float(settings["momentum"])
    rng = np.random.default_rng([seed, hidden_units, int(round(momentum * 1000)), len(y)])
    model = TwoLayerNeuralNetwork(hidden_units=hidden_units, learning_rate = 0.1, momentum = momentum,  seed= int(rng.integers(2**31)))
    best_accuracy = -1.0
    for curr_epoch in range(1, epochs + 1):
        model.train_epoch(x,y,rng,progress_every=0)
        accuracy = model.accuracy(x_val, y_val)
        
        # only replaces if a better epoch occurs
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            model.best_epoch = curr_epoch
            best_weights = (model.weights_input_hidden.copy(), model.weights_hidden_output.copy())
    model.weights_input_hidden, model.weights_hidden_output = best_weights
    return model

def predict(model: TwoLayerNeuralNetwork, x: np.ndarray) -> np.ndarray:
    return model.predict(x)

def describe(model: TwoLayerNeuralNetwork) -> dict[str, object]:
    #gives the size of the model and number of weights including bias weights
    hidden_units = model.hidden_units
    return {"n_weights": hidden_units * (NUM_INPUTS + 1) + NUM_CLASSES * (hidden_units + 1), "best_epoch": model.best_epoch}
    
            
        

def parse_arguments(argv: Iterable[str] | None = None) -> argparse.Namespace:
    #parse commandline arguments using argparse
    parser = argparse.ArgumentParser(
        description="Train the specified MNIST two-layer sigmoid neural network."
    )
    parser.add_argument(
        "--train-csv",
        required=True,
        help="Path to the labelled MNIST training CSV (label + 784 pixel columns).",
    )
    parser.add_argument(
        "--test-csv",
        required=True,
        help="Path to the labelled MNIST test CSV (label + 784 pixel columns).",
    )
    parser.add_argument(
        "--experiment",
        choices=["1", "2", "3", "all"],
        default="all",
        help="Which assignment experiment to run (default: all).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (assignment default: 50).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for repeatable experiments (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("mnist_results"),
        help="Directory for plots, confusion matrices, histories, and weights.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=1024,
        help="Batch size used only for accuracy/prediction evaluation (default: 1024).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5000,
        help="Print training progress after this many updates; use 0 to disable.",
    )
    args = parser.parse_args(argv)

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be at least 1")
    if args.progress_every < 0:
        parser.error("--progress-every must be non-negative")
    return args


def main(argv: Iterable[str] | None = None) -> int:
    #run the experiments and save the data
    args = parse_arguments(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        X_train, y_train = load_mnist_csv(args.train_csv)
        X_test, y_test = load_mnist_csv(args.test_csv)
        if len(X_train) == 0 or len(X_test) == 0:
            raise ValueError("Training and test files must both contain examples.")
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    definitions = experiment_definitions()
    if args.experiment == "all":
        selected_experiments = ["1", "2", "3"]
    else:
        selected_experiments = [args.experiment]

    configurations_by_key: dict[str, ExperimentConfig] = {}
    for experiment_id in selected_experiments:
        for config in definitions[experiment_id]:
            configurations_by_key[config.key] = config

    results_by_key: dict[str, dict[str, object]] = {}
    try:
        for config in configurations_by_key.values():
            results_by_key[config.key] = train_configuration(
                config=config,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                epochs=args.epochs,
                seed=args.seed,
                output_dir=args.output_dir,
                evaluation_batch_size=args.eval_batch_size,
                progress_every=args.progress_every,
            )
    except KeyboardInterrupt:
        return 130

    experiment_titles = {
        "1": "Experiment 1 - Number of hidden units",
        "2": "Experiment 2 - Momentum",
        "3": "Experiment 3 - Training-set size",
    }
    for experiment_id in selected_experiments:
        plot_configurations = definitions[experiment_id]
        save_accuracy_plot(
            experiment_titles[experiment_id],
            plot_configurations,
            results_by_key,
            args.output_dir / f"experiment{experiment_id}_accuracy.png",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())