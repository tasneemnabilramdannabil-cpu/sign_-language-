import torch

from .data import FEATURES, resample
from .models import build_model


class SignClassifier:
    def __init__(self, model, labels, seq_len, mean, std, features="all"):
        self.model = model.eval()
        self.labels = labels
        self.seq_len = seq_len
        self.mean = mean
        self.std = std
        self.features = features

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model = build_model(checkpoint["architecture"], checkpoint["num_features"], len(checkpoint["labels"]))
        model.load_state_dict(checkpoint["state_dict"])
        return cls(model.to(device), checkpoint["labels"], checkpoint["seq_len"],
                   checkpoint["mean"].to(device), checkpoint["std"].to(device),
                   checkpoint.get("features", "hands" if checkpoint.get("hands_only") else "all"))

    @torch.no_grad()
    def predict_proba(self, sequence):
        x = resample(sequence, self.seq_len)
        x = FEATURES[self.features](x)
        x = torch.from_numpy(x).to(self.mean.device)
        x = (x - self.mean) / self.std
        return torch.softmax(self.model(x.unsqueeze(0)), dim=1)[0].cpu().numpy()

    def predict(self, sequence):
        probabilities = self.predict_proba(sequence)
        index = int(probabilities.argmax())
        return self.labels[index], float(probabilities[index])
