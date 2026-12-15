
import os
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split


# =====================================
# 1. Settings
# =====================================

SEED = 42
BATCH_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 1e-3
HIDDEN_SIZE = 128
DROPOUT = 0.4

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "processed_data")
MODEL_PATH = os.path.join(BASE_DIR, "best_sign_model.pth")


# =====================================
# 2. Reproducibility
# =====================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =====================================
# 3. LSTM Model
# =====================================

class SignLSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        num_classes,
        dropout=0.4
    ):
        super(SignLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_size,
            num_classes
        )

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.dropout(out)

        out = self.fc(out)

        return out


# =====================================
# 4. Evaluation Function
# =====================================

def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for bx, by in loader:

            bx = bx.to(device)
            by = by.to(device)

            outputs = model(bx)

            loss = criterion(outputs, by)

            total_loss += loss.item() * bx.size(0)

            predicted = torch.argmax(outputs, dim=1)

            correct += (predicted == by).sum().item()

            total += by.size(0)

    avg_loss = total_loss / total

    accuracy = (correct / total) * 100

    return avg_loss, accuracy


# =====================================
# 5. Main Function
# =====================================

def main():

    print("=" * 45)
    print("SIGN LANGUAGE RECOGNITION")
    print("=" * 45)

    # Load dataset

    X = np.load(
        os.path.join(DATA_DIR, "X.npy")
    ).astype(np.float32)

    y = np.load(
        os.path.join(DATA_DIR, "y.npy")
    ).astype(np.int64).reshape(-1)

    label_names = np.load(
        os.path.join(DATA_DIR, "label_names.npy"),
        allow_pickle=True
    )

    # Ensure labels are consecutive

    unique_labels, y = np.unique(
        y,
        return_inverse=True
    )

    num_samples, seq_len, num_features = X.shape

    num_classes = len(unique_labels)

    print(f"Samples: {num_samples}")
    print(f"Sequence length: {seq_len}")
    print(f"Features: {num_features}")
    print(f"Classes: {num_classes}")

    if len(y) != num_samples:
        raise ValueError("X and y sizes do not match!")

    if len(label_names) != num_classes:
        raise ValueError("Number of labels does not match classes!")

    # =================================
    # 6. Split Dataset
    # =================================

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=0.25,
        random_state=SEED,
        stratify=y_trainval
    )

    print("\nDataset Split:")
    print("Training:", len(X_train))
    print("Validation:", len(X_val))
    print("Testing:", len(X_test))

    # =================================
    # 7. Create Tensor Datasets
    # =================================

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train.astype(np.int64))
    )

    val_dataset = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val.astype(np.int64))
    )

    test_dataset = TensorDataset(
        torch.from_numpy(X_test),
        torch.from_numpy(y_test.astype(np.int64))
    )

    # =================================
    # 8. Create DataLoaders
    # =================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # =================================
    # 9. Select Device
    # =================================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nUsing device:", device)

    # =================================
    # 10. Initialize Model
    # =================================

    model = SignLSTM(
        input_size=num_features,
        hidden_size=HIDDEN_SIZE,
        num_classes=num_classes,
        dropout=DROPOUT
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    best_val_acc = 0.0

    # =================================
    # 11. Training Loop
    # =================================

    print("\nStarting Training...\n")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        train_loss = 0.0

        for bx, by in train_loader:

            bx = bx.to(device)
            by = by.to(device)

            optimizer.zero_grad()

            outputs = model(bx)

            loss = criterion(outputs, by)

            loss.backward()

            optimizer.step()

            train_loss += loss.item() * bx.size(0)

        train_loss /= len(train_dataset)

        # =================================
        # 12. Validation
        # =================================

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        # Save best model

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

        # Print progress

        if epoch == 1 or epoch % 5 == 0:

            print(
                f"Epoch [{epoch:02d}/{EPOCHS}] | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2f}%"
            )

    # =================================
    # 13. Load Best Model
    # =================================

    print("\nLoading best model...")

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

    # =================================
    # 14. Final Test Evaluation
    # =================================

    test_loss, test_acc = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    print("\n" + "=" * 45)
    print("TRAINING COMPLETED")
    print("=" * 45)

    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")

    print("\nModel saved at:")
    print(MODEL_PATH)


# =====================================
# 15. Run Program
# =====================================

if __name__ == "__main__":
    main()
    