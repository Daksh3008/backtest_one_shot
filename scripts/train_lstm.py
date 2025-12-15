# scripts/train_lstm.py

import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import StandardScaler

from scripts.dataset_builder import SeqDataset

CLOSE_COL = "brent_Close"


# ---------------------------------------------------------
# Self-Attention block
# ---------------------------------------------------------

class Attention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1)

    def forward(self, h):
        score = self.v(torch.tanh(self.W(h))).squeeze(-1)   # (B, T)
        weights = torch.softmax(score, dim=1)               # (B, T)
        ctx = torch.sum(h * weights.unsqueeze(-1), dim=1)   # (B, H)
        return ctx


# ---------------------------------------------------------
# LSTM + Attention (predicts next-step log-return)
# ---------------------------------------------------------

class LSTMAttentionModel(LightningModule):
    def __init__(self, input_dim, hidden_dim=64, num_layers=1, dropout=0.2, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.attn = Attention(hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)

        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        h, _ = self.lstm(x)             # (B, T, H)
        ctx = self.attn(h)              # (B, H)
        out = self.fc(ctx)              # (B, 1)
        return out.squeeze(-1)

    def training_step(self, batch, _):
        X, y = batch
        pred = self(X)
        loss = self.loss_fn(pred, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, _):
        X, y = batch
        pred = self(X)
        loss = self.loss_fn(pred, y)
        self.log("val_loss", loss, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ---------------------------------------------------------
# Prepare XY
# ---------------------------------------------------------

def _extract_xy(train_df):
    if "log_ret" not in train_df.columns:
        raise ValueError("Expected 'log_ret' in train_df")

    y = train_df["log_ret"].astype(float)
    X = train_df.drop(columns=["log_ret"]).astype(float)

    return X, y, list(X.columns)


# ---------------------------------------------------------
# Train model
# ---------------------------------------------------------

def train_and_get_model(train_df, params):

    seq_len = params.get("seq_len", 40)
    batch_size = params.get("batch_size", 32)
    epochs = params.get("epochs", 30)
    hidden_dim = params.get("hidden_dim", 32)
    num_layers = params.get("layers", 1)
    dropout = params.get("dropout", 0.2)
    lr = params.get("lr", 1e-3)

    save_path = params.get("save_path", "models/lstm")
    os.makedirs(save_path, exist_ok=True)

    X, y, feature_cols = _extract_xy(train_df)

    n = len(train_df)
    n_train = int(n * 0.9)

    if n_train <= seq_len + 10:
        raise ValueError("Not enough data")

    X_tr = X.iloc[:n_train]
    y_tr = y.iloc[:n_train]

    X_val = X.iloc[n_train - seq_len:]
    y_val = y.iloc[n_train - seq_len:]

    scaler = StandardScaler()
    scaler.fit(X_tr)

    X_tr_s = pd.DataFrame(scaler.transform(X_tr), index=X_tr.index, columns=feature_cols)
    X_val_s = pd.DataFrame(scaler.transform(X_val), index=X_val.index, columns=feature_cols)

    train_ds = SeqDataset(X_tr_s, y_tr, seq_len)
    val_ds = SeqDataset(X_val_s, y_val, seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = LSTMAttentionModel(
        input_dim=len(feature_cols),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        lr=lr,
    )

    ckpt = ModelCheckpoint(
        dirpath=save_path,
        save_top_k=1,
        monitor="val_loss",
        mode="min",
    )
    es = EarlyStopping(monitor="val_loss", patience=5, mode="min")

    trainer = Trainer(
        max_epochs=epochs,
        accelerator="auto",
        logger=False,
        callbacks=[ckpt, es],
    )
    trainer.fit(model, train_loader, val_loader)

    best = LSTMAttentionModel.load_from_checkpoint(ckpt.best_model_path)

    return {
        "model": best.eval(),
        "scaler": scaler,
        "feature_cols": feature_cols,
        "seq_len": seq_len,
        "close_col": CLOSE_COL,
    }


# ---------------------------------------------------------
# Recursive forecasting
# ---------------------------------------------------------

@torch.no_grad()
def predict_recursive(model_bundle, full_df, start_price, predict_dates):

    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    feature_cols = model_bundle["feature_cols"]
    seq_len = model_bundle["seq_len"]
    close_col = model_bundle["close_col"]

    df = full_df.sort_index()

    # move model to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # scaled full history
    X_all = scaler.transform(df[feature_cols])
    X_all = pd.DataFrame(X_all, index=df.index, columns=feature_cols)

    # find window start
    first_pred = predict_dates[0]
    hist_idx = X_all.index[X_all.index < first_pred]
    start_date = hist_idx[-1]
    pos = X_all.index.get_loc(start_date)

    window_idx = X_all.index[pos - seq_len + 1 : pos + 1]

    # ALWAYS PUT WINDOW ON SAME DEVICE
    window = torch.tensor(
        X_all.loc[window_idx].values,
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)

    close_idx = feature_cols.index(close_col)
    curr_price = start_price

    preds = []

    for _ in range(len(predict_dates)):
        # forward pass MUST be on same device
        logret = float(model(window).detach().cpu().numpy())
        curr_price *= np.exp(logret)
        preds.append(curr_price)

        # inverse scale last row (CPU)
        last_scaled = window[0, -1].detach().cpu().numpy().reshape(1, -1)
        last_unscaled = scaler.inverse_transform(last_scaled)[0]
        last_unscaled[close_idx] = curr_price

        # rescale
        new_scaled = scaler.transform(last_unscaled.reshape(1, -1))[0]

        # convert to tensor ON DEVICE
        new_row = torch.tensor(
            new_scaled,
            dtype=torch.float32,
            device=device
        ).view(1, 1, -1)

        # roll
        window = torch.cat([window[:, 1:, :], new_row], dim=1)

    return pd.Series(preds, index=predict_dates, name="lstm_pred")
