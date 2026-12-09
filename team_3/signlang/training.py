import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import Normalizer, hand_features, stratified_split
from .metrics import classification_report, confusion_matrix, plot_confusion_matrix, plot_history
from .models import build_model

log = logging.getLogger(__name__)


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


@torch.no_grad()
def evaluate(model, samples, targets, loss_fn):
    model.eval()
    logits = model(samples)
    return loss_fn(logits, targets).item(), logits.argmax(dim=1)


def fit(model, train_set, val_set, epochs, patience, batch_size, lr, noise_std):
    loader = DataLoader(TensorDataset(*train_set), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=patience // 3)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_score, best_state, best_epoch = None, None, 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for x, y in loader:
            x = x + torch.randn_like(x) * noise_std
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item() * len(y)

        val_loss, val_pred = evaluate(model, *val_set, loss_fn)
        val_accuracy = (val_pred == val_set[1]).float().mean().item()
        history["train_loss"].append(running_loss / len(train_set[1]))
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        scheduler.step(val_accuracy)

        score = (val_accuracy, -val_loss)
        if best_score is None or score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    log.info("  stopped at epoch %d, best epoch %d", epoch + 1, best_epoch + 1)
    return history, best_score


def run(samples, targets, labels, output_dir, architectures=("lstm", "gru", "cnn1d"), seq_len=30,
        epochs=150, patience=20, batch_size=32, lr=1e-3, noise_std=0.05,
        val_fraction=0.15, test_fraction=0.15, seed=42, device="cpu", hands_only=False, splits=None):
    rng = set_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if hands_only:
        samples = hand_features(samples)

    train_idx, val_idx, test_idx = splits if splits is not None else stratified_split(targets, val_fraction, test_fraction, rng)
    normalizer = Normalizer.fit(samples[train_idx])

    def to_tensors(indices):
        x = torch.from_numpy(normalizer(samples[indices])).to(device)
        y = torch.from_numpy(targets[indices]).to(device)
        return x, y

    train_set, val_set, test_set = map(to_tensors, (train_idx, val_idx, test_idx))
    log.info("%d samples, %d classes, sequence shape %s | train/val/test = %d/%d/%d",
             len(samples), len(labels), samples.shape[1:], len(train_idx), len(val_idx), len(test_idx))

    results, histories, best = {}, {}, None
    for name in architectures:
        set_seed(seed)
        log.info("Training %s", name)
        model = build_model(name, samples.shape[2], len(labels)).to(device)
        history, score = fit(model, train_set, val_set, epochs, patience, batch_size, lr, noise_std)
        _, test_pred = evaluate(model, *test_set, nn.CrossEntropyLoss())

        matrix = confusion_matrix(test_set[1].cpu().numpy(), test_pred.cpu().numpy(), len(labels))
        report = classification_report(matrix, labels)
        with torch.no_grad():
            top5 = model(test_set[0]).topk(min(5, len(labels)), dim=1).indices
        report["top5_accuracy"] = round((top5 == test_set[1][:, None]).any(dim=1).float().mean().item(), 4)
        report["val_accuracy"] = round(score[0], 4)
        report["confusion_matrix"] = matrix.tolist()
        plot_confusion_matrix(matrix, labels, f"{name.upper()}  test accuracy {report['accuracy']:.2%}",
                              output_dir / f"confusion_{name}.png")

        results[name] = report
        histories[name] = history
        log.info("  val accuracy %.2f%% | test accuracy %.2f%% | macro F1 %.3f",
                 score[0] * 100, report["accuracy"] * 100, report["macro_f1"])
        if best is None or score > best[1]:
            best = (name, score, model)

    best_name, _, best_model = best
    torch.save({
        "architecture": best_name,
        "state_dict": {k: v.cpu() for k, v in best_model.state_dict().items()},
        "labels": list(labels),
        "num_features": int(samples.shape[2]),
        "seq_len": int(seq_len),
        "hands_only": hands_only,
        "mean": torch.from_numpy(normalizer.mean),
        "std": torch.from_numpy(normalizer.std),
    }, output_dir / "best_model.pt")
    plot_history(histories, output_dir / "training_curves.png")

    summary = {"best_model": best_name, "test_accuracy": results[best_name]["accuracy"], "models": results}
    (output_dir / "report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Best model: %s (test accuracy %.2f%%) saved to %s",
             best_name, summary["test_accuracy"] * 100, output_dir / "best_model.pt")
    return summary
