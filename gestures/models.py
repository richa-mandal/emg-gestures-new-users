"""Two classic models on features, and a small neural network on the raw signal."""

import lightgbm as lgb
import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from torch import nn

CLASSES = 11


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def boosting(seed=0):
    return lgb.LGBMClassifier(
        n_estimators=120, learning_rate=0.1, num_leaves=31, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbose=-1,
    )


class ConvNet(nn.Module):
    """Three 1-D convolutions slide along time; averaging over time gives the final features."""

    def __init__(self, channels=10, classes=CLASSES):
        super().__init__()

        def block(inputs, outputs, width, stride):
            return nn.Sequential(
                nn.Conv1d(inputs, outputs, width, stride, padding=width // 2),
                nn.BatchNorm1d(outputs),
                nn.ReLU(),
            )

        self.body = nn.Sequential(block(channels, 32, 9, 2), block(32, 64, 7, 2), block(64, 96, 5, 2))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(192, classes))

    def forward(self, x):
        h = self.body(x)
        # Average = typical activity, standard deviation = how much it varies.
        return self.head(torch.cat([h.mean(dim=2), h.std(dim=2)], dim=1))


def train_convnet(x, y, epochs=4, batch=512, seed=0):
    torch.manual_seed(seed)
    model = ConvNet(x.shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    steps = epochs * (len(x) // batch + 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, total_steps=steps)
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    model.train()
    for _ in range(epochs):
        for index in torch.randperm(len(x)).split(batch):
            loss = nn.functional.cross_entropy(model(x[index]), y[index])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def predict_convnet(model, x, batch=4096):
    parts = [model(chunk).argmax(dim=1) for chunk in torch.as_tensor(x).split(batch)]
    return torch.cat(parts).numpy() if parts else np.array([], dtype=int)
