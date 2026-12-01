from torch import nn


class RecurrentClassifier(nn.Module):
    def __init__(self, cell, num_features, num_classes, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.rnn = cell(num_features, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output[:, -1])


class ConvClassifier(nn.Module):
    def __init__(self, num_features, num_classes, channels=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(num_features, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_classes),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2))


ARCHITECTURES = {
    "lstm": lambda f, c: RecurrentClassifier(nn.LSTM, f, c),
    "gru": lambda f, c: RecurrentClassifier(nn.GRU, f, c),
    "cnn1d": lambda f, c: ConvClassifier(f, c),
}


def build_model(name, num_features, num_classes):
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{name}', choose from {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[name](num_features, num_classes)
