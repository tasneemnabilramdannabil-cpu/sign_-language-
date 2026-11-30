import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split


class SignLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        
        lstm_out, _ = self.lstm(x)
        
        last_step = lstm_out[:, -1, :]
        out = self.dropout(last_step)
        return self.fc(out)


def main():
    data_dir = "processed_data"
    X = np.load(os.path.join(data_dir, "X.npy")).astype(np.float32)
    y = np.load(os.path.join(data_dir, "y.npy")).astype(np.int64)
    label_names = np.load(os.path.join(data_dir, "label_names.npy"), allow_pickle=True)

    num_samples, seq_len, num_features = X.shape
    num_classes = len(label_names)
    print(f"Loaded X: {X.shape}, y: {y.shape}, classes: {num_classes}")

    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_dataset = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = SignLSTM(
        input_size=num_features,
        hidden_size=128,
        num_classes=num_classes,
        dropout=0.4,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 40
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)

        train_loss /= len(train_dataset)

    
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                preds = model(bx)
                predicted = torch.argmax(preds, dim=1)
                correct += (predicted == by).sum().item()
                total += by.size(0)

        test_acc = (correct / total) * 100.0
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), "best_sign_model.pth")

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs}] | Train Loss: {train_loss:.4f} | Test Acc: {test_acc:.2f}%")

    print(f"\nBest Test Accuracy: {best_acc:.2f}%")
    print("Saved best model weights to 'best_sign_model.pth'")


if __name__ == "__main__":
    main()