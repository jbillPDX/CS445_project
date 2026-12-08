from pathlib import Path
import numpy as np
import pandas as pd
import utils.mnist_reader as reader
from nn import NUM_CLASSES

#every method gets its data from here so they all use the same split and scaling
VALIDATION_SIZE = 10000
VALIDATION_SEED = 0  #do not change, every method has to use the same validation set

def load_images(dataset: str, data_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    #load the train or test images of a dataset and scale the pixels to [0, 1]
    data_dir = Path(data_dir)
    if dataset == "mnist":
        #the kaggle csv has a header row and the label is the first column
        raw = pd.read_csv(data_dir / f"mnist_{split}.csv", dtype=np.float32).to_numpy()
        pixels = raw[:, 1:]
        y = raw[:, 0].astype(np.int64)
    else:
        #fashion mnist gz files, the same reader that svm.py uses
        kind = "train" if split == "train" else "t10k"
        pixels, y = reader.load_mnist(str(data_dir), kind=kind)
        y = y.astype(np.int64)
    print(f"Loaded {len(y):,} {dataset} {split} examples from {data_dir}", flush=True)
    return pixels.astype(np.float32) / np.float32(255.0), y

def load_train(dataset: str, data_dir: str | Path = "data") -> tuple[np.ndarray, np.ndarray]:
    #the 60,000 training images, before the validation split
    return load_images(dataset, data_dir, "train")

def load_test(dataset: str, data_dir: str | Path = "data") -> tuple[np.ndarray, np.ndarray]:
    #the 10,000 test images, only the final stage of the runner should call this
    return load_images(dataset, data_dir, "test")

def class_counts(class_sizes: np.ndarray, total: int) -> np.ndarray:
    #how many images to take from each class so that the counts add up to exactly total
    exact = class_sizes * total / class_sizes.sum()
    counts = np.floor(exact).astype(np.int64)
    leftover = total - counts.sum()
    counts[np.argsort(exact - counts)[::-1][:leftover]] += 1
    return counts

def make_split(y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    #fixed validation split with the same share of every class, returns row numbers
    #the training subsets are only drawn from pool_idx
    rng = np.random.default_rng(VALIDATION_SEED)
    class_sizes = np.bincount(y_train, minlength=NUM_CLASSES)
    counts = class_counts(class_sizes, VALIDATION_SIZE)
    selected: list[np.ndarray] = []
    for digit in range(NUM_CLASSES):
        digit_indices = np.flatnonzero(y_train == digit)
        selected.append(rng.choice(digit_indices, size=counts[digit], replace=False))
    validation_idx = np.sort(np.concatenate(selected))
    pool_idx = np.setdiff1d(np.arange(len(y_train)), validation_idx)
    return pool_idx, validation_idx

def subset_indices(y_train: np.ndarray, pool_idx: np.ndarray, size: int, seed: int) -> np.ndarray:
    #training subset with the same share of every class, returns row numbers
    #the same seed and size always give the same subset
    y_pool = y_train[pool_idx]
    rng = np.random.default_rng([seed, size])
    class_sizes = np.bincount(y_pool, minlength=NUM_CLASSES)
    counts = class_counts(class_sizes, size)
    selected: list[np.ndarray] = []
    for digit in range(NUM_CLASSES):
        digit_indices = pool_idx[y_pool == digit]
        selected.append(rng.choice(digit_indices, size=counts[digit], replace=False))
    return np.sort(np.concatenate(selected))
