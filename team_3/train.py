import argparse
import logging

import torch

from signlang.data import load_dataset, split_from_csv
from signlang.models import ARCHITECTURES
from signlang.training import run


def parse_args():
    parser = argparse.ArgumentParser(description="Train and compare sign language sequence classifiers.")
    parser.add_argument("--data", default="data", help="dataset root containing one folder of .npy files per class")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--models", nargs="+", default=list(ARCHITECTURES), choices=list(ARCHITECTURES))
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--features", default="all", choices=["all", "hands", "body"],
                        help="all: raw keypoints; hands: wrist-relative hand shape; body: upper body and hands relative "
                             "to the shoulders (hands and body need the 258-value keypoints)")
    parser.add_argument("--split-csv", help="CSV with Filename and Split columns; default is a random stratified split")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    samples, targets, labels, files = load_dataset(args.data, args.seq_len, with_files=True)
    splits = split_from_csv(files, args.split_csv) if args.split_csv else None
    run(samples, targets, labels, args.output, architectures=args.models, seq_len=args.seq_len,
        epochs=args.epochs, patience=args.patience, batch_size=args.batch_size, lr=args.lr,
        seed=args.seed, device=device, features=args.features, splits=splits)


if __name__ == "__main__":
    main()
