import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import mean_squared_error
import numpy as np

class NeuralNetwork(nn.Module):
    def __init__(self, input_dim):
        super(NeuralNetwork, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 4096),
            nn.ReLU(),
            nn.BatchNorm1d(4096),
            nn.Dropout(0.3),
            nn.Linear(4096, 2048),
            nn.ReLU(),
            nn.BatchNorm1d(2048),
            nn.Dropout(0.3),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 1)
        )

    def forward(self, x):
        return self.model(x)


# Early stopping utility
class EarlyStopping:
    def __init__(self, patience=80, restore_best_weights=True):
        self.patience = patience
        self.best_loss = float('inf')
        self.counter = 0
        self.restore_best_weights = restore_best_weights
        self.best_model_state = None

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_model_state = model.state_dict()
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore_weights(self, model):
        if self.restore_best_weights and self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)

# RMSE loss function
def rmse_loss(predictions, targets):
    return torch.sqrt(nn.MSELoss()(predictions, targets))


# Training loop
def train_model(model, train_loader, val_loader, optimizer, scheduler, epochs, patience):
    early_stopping = EarlyStopping(patience=patience, restore_best_weights=True)
    criterion = rmse_loss

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_val, y_val in val_loader:
                val_outputs = model(X_val)
                loss = criterion(val_outputs, y_val)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        scheduler.step(val_loss)

        print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        if early_stopping(val_loss, model):
            print("Early stopping triggered.")
            break

    early_stopping.restore_weights(model)
