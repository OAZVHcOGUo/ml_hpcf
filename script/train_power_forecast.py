import argparse
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset"
RESULT_DIR = PROJECT_ROOT / "results"

POWER_RAW = DATA_DIR / "household_power_consumption.txt"
POWER_DAILY = DATA_DIR / "household_power_consumption_day.txt"
WEATHER_MONTHLY = DATA_DIR / "MENSQ_92_previous-1950-2024.csv"

POWER_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
WEATHER_COLUMNS = ["RR", "NBJRR1", "NBJRR5", "NBJRR10"]
TARGET_COLUMN = "Global_active_power"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_daily_power(raw_path: Path, daily_path: Path) -> None:
    if daily_path.exists():
        return
    print(f"[data] daily file not found, building {daily_path}")
    df = pd.read_csv(raw_path, sep=";", na_values="?", low_memory=False)
    for col in POWER_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    grouped = (
        df.groupby("Date", sort=False)
        .agg(
            {
                "Global_active_power": "sum",
                "Global_reactive_power": "sum",
                "Voltage": "mean",
                "Global_intensity": "mean",
                "Sub_metering_1": "sum",
                "Sub_metering_2": "sum",
                "Sub_metering_3": "sum",
            }
        )
        .reset_index()
    )
    grouped.to_csv(daily_path, sep=";", index=False)


def load_power_data(daily_path: Path) -> pd.DataFrame:
    df = pd.read_csv(daily_path, sep=";")
    df["date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("date").reset_index(drop=True)
    for col in POWER_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[POWER_COLUMNS] = df[POWER_COLUMNS].interpolate(limit_direction="both")
    df["sub_metering_remainder"] = (
        df["Global_active_power"] * 1000.0 / 60.0
        - df["Sub_metering_1"]
        - df["Sub_metering_2"]
        - df["Sub_metering_3"]
    )
    return df


def choose_weather_station(weather: pd.DataFrame, station: str) -> str:
    if station != "auto":
        return station
    candidates = []
    for name, part in weather.groupby("NOM_USUEL"):
        target = part[(part["AAAAMM"] >= 200612) & (part["AAAAMM"] <= 201011)]
        if target.empty:
            continue
        complete = sum(target[col].notna().sum() for col in WEATHER_COLUMNS)
        candidates.append((complete, len(target), name))
    if not candidates:
        raise ValueError("No weather station covers the target power-data period.")
    candidates.sort(reverse=True)
    return candidates[0][2]


def merge_weather(power: pd.DataFrame, weather_path: Path, station: str) -> pd.DataFrame:
    if not weather_path.exists():
        print("[data] weather file not found, training with power features only")
        return power
    weather = pd.read_csv(weather_path, sep=";")
    weather["AAAAMM"] = pd.to_numeric(weather["AAAAMM"], errors="coerce")
    for col in WEATHER_COLUMNS:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")
    station = choose_weather_station(weather, station)
    weather = weather[weather["NOM_USUEL"] == station].copy()
    weather = weather[["AAAAMM"] + WEATHER_COLUMNS]
    weather = weather.sort_values("AAAAMM").drop_duplicates("AAAAMM", keep="last")
    power = power.copy()
    power["AAAAMM"] = power["date"].dt.year * 100 + power["date"].dt.month
    merged = power.merge(weather, on="AAAAMM", how="left")
    merged[WEATHER_COLUMNS] = merged[WEATHER_COLUMNS].interpolate(limit_direction="both")
    merged[WEATHER_COLUMNS] = merged[WEATHER_COLUMNS].fillna(0.0)
    print(f"[data] merged weather station: {station}")
    return merged


class WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def make_windows(values: np.ndarray, target: np.ndarray, input_len: int, horizon: int):
    xs, ys = [], []
    for start in range(0, len(values) - input_len - horizon + 1):
        mid = start + input_len
        end = mid + horizon
        xs.append(values[start:mid])
        ys.append(target[mid:end])
    return np.asarray(xs), np.asarray(ys)


class LSTMForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, d_model: int, nhead: int, layers: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, horizon))

    def forward(self, x):
        x = self.pos(self.input_proj(x))
        x = self.encoder(x)
        return self.head(x[:, -1])


class MovingAverageDecomposition(nn.Module):
    """Split a sequence into smooth trend and high-frequency seasonal parts."""

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        pad = (self.kernel_size - 1) // 2
        front = x[:, :1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        trend = self.pool(torch.cat([front, x, end], dim=1).transpose(1, 2)).transpose(1, 2)
        seasonal = x - trend
        return seasonal, trend


class MultiScaleTemporalBlock(nn.Module):
    """Depthwise dilated convolutions capture short, weekly, and monthly local patterns."""

    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        specs = [(3, 1), (5, 2), (7, 4)]
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        d_model,
                        d_model,
                        kernel_size=kernel,
                        padding=dilation * (kernel - 1) // 2,
                        dilation=dilation,
                        groups=d_model,
                    ),
                    nn.Conv1d(d_model, d_model, kernel_size=1),
                    nn.GELU(),
                )
                for kernel, dilation in specs
            ]
        )
        self.fuse = nn.Conv1d(d_model * len(specs), d_model, kernel_size=1)
        self.gate = nn.Conv1d(d_model * len(specs), d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x_conv = x.transpose(1, 2)
        multi_scale = torch.cat([branch(x_conv) for branch in self.branches], dim=1)
        fused = torch.tanh(self.fuse(multi_scale)) * torch.sigmoid(self.gate(multi_scale))
        fused = fused.transpose(1, 2)
        return self.norm(x + self.dropout(fused))


class CNNTransformerForecaster(nn.Module):
    """Trend-seasonal gated multi-scale CNN Transformer for long-horizon power forecasting."""

    def __init__(
        self,
        input_dim: int,
        horizon: int,
        input_len: int,
        d_model: int,
        nhead: int,
        layers: int,
        dropout: float,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.decomposition = MovingAverageDecomposition(kernel_size=25)
        self.local_encoder = MultiScaleTemporalBlock(d_model, dropout)
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        self.trend_residual = nn.Sequential(
            nn.LayerNorm(input_len),
            nn.Linear(input_len, horizon),
        )

    def forward(self, x):
        target_history = x[:, :, 0]
        hidden = self.input_proj(x)
        seasonal, trend = self.decomposition(hidden)
        local_seasonal = self.local_encoder(seasonal)
        gate = self.fusion_gate(torch.cat([hidden, trend, local_seasonal], dim=-1))
        tokens = gate * local_seasonal + (1.0 - gate) * trend
        encoded = self.encoder(self.pos(tokens))
        weights = torch.softmax(self.attn_pool(encoded), dim=1)
        context = torch.sum(weights * encoded, dim=1)
        sequence_summary = torch.cat([encoded[:, -1], context], dim=-1)
        return self.head(sequence_summary) + self.trend_residual(target_history)


def build_model(name: str, input_dim: int, horizon: int, args: argparse.Namespace) -> nn.Module:
    if name == "lstm":
        return LSTMForecaster(input_dim, horizon, args.hidden_dim, args.layers, args.dropout)
    if name == "transformer":
        return TransformerForecaster(input_dim, horizon, args.d_model, args.nhead, args.layers, args.dropout)
    if name == "cnn_transformer":
        return CNNTransformerForecaster(
            input_dim,
            horizon,
            args.input_len,
            args.d_model,
            args.nhead,
            args.layers,
            args.dropout,
        )
    raise ValueError(f"Unknown model: {name}")


def split_and_scale(df: pd.DataFrame, feature_cols: list[str], input_len: int, horizon: int, train_ratio: float):
    train_days = int(len(df) * train_ratio)
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    feature_scaler.fit(df.loc[: train_days - 1, feature_cols])
    target_scaler.fit(df.loc[: train_days - 1, [TARGET_COLUMN]])

    features = feature_scaler.transform(df[feature_cols]).astype(np.float32)
    target_scaled = target_scaler.transform(df[[TARGET_COLUMN]]).reshape(-1).astype(np.float32)
    x_all, y_all = make_windows(features, target_scaled, input_len, horizon)

    sample_starts = np.arange(len(x_all))
    sample_target_ends = sample_starts + input_len + horizon
    train_mask = sample_target_ends <= train_days
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(~train_mask)[0]
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Not enough samples. Try a smaller horizon or train_ratio.")
    return x_all[train_idx], y_all[train_idx], x_all[test_idx], y_all[test_idx], target_scaler


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, scaler: StandardScaler):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).cpu().numpy()
            preds.append(pred)
            trues.append(y.numpy())
    pred_scaled = np.concatenate(preds)
    true_scaled = np.concatenate(trues)
    pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).reshape(pred_scaled.shape)
    true = scaler.inverse_transform(true_scaled.reshape(-1, 1)).reshape(true_scaled.shape)
    mse = float(np.mean((pred - true) ** 2))
    mae = float(np.mean(np.abs(pred - true)))
    return mse, mae, pred, true


def train_once(
    model_name: str,
    horizon: int,
    seed: int,
    df: pd.DataFrame,
    feature_cols: list[str],
    args: argparse.Namespace,
    device: torch.device,
):
    set_seed(seed)
    x_train, y_train, x_test, y_test, target_scaler = split_and_scale(
        df, feature_cols, args.input_len, horizon, args.train_ratio
    )
    train_loader = DataLoader(
        WindowDataset(x_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    test_loader = DataLoader(WindowDataset(x_test, y_test), batch_size=args.batch_size, shuffle=False)

    model = build_model(model_name, len(feature_cols), horizon, args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    best_state = None
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(float(loss.item()))
        if np.mean(losses) < best_loss:
            best_loss = float(np.mean(losses))
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(f"[train] {model_name} horizon={horizon} seed={seed} epoch={epoch} loss={np.mean(losses):.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    mse, mae, pred, true = evaluate(model, test_loader, device, target_scaler)
    return mse, mae, pred, true


def plot_prediction(true: np.ndarray, pred: np.ndarray, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(true[0], label="Ground Truth", linewidth=2)
    plt.plot(pred[0], label="Prediction", linewidth=2)
    plt.title(title)
    plt.xlabel("Future day")
    plt.ylabel("Global active power")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def run_experiments(args: argparse.Namespace) -> None:
    build_daily_power(POWER_RAW, POWER_DAILY)
    df = load_power_data(POWER_DAILY)
    if args.use_weather:
        df = merge_weather(df, WEATHER_MONTHLY, args.weather_station)

    feature_cols = POWER_COLUMNS + ["sub_metering_remainder"]
    if args.use_weather and WEATHER_MONTHLY.exists():
        feature_cols += WEATHER_COLUMNS
    df[feature_cols] = df[feature_cols].interpolate(limit_direction="both").fillna(0.0)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[env] device={device}")
    print(f"[data] days={len(df)} features={feature_cols}")

    horizons = [90, 365] if args.horizon == "all" else [int(args.horizon)]
    models = ["lstm", "transformer", "cnn_transformer"] if args.model == "all" else [args.model]
    seeds = [args.seed + i for i in range(args.repeats)]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for horizon in horizons:
        for model_name in models:
            metrics = []
            first_pred = first_true = None
            for seed in seeds:
                mse, mae, pred, true = train_once(model_name, horizon, seed, df, feature_cols, args, device)
                print(f"[eval] {model_name} horizon={horizon} seed={seed} MSE={mse:.4f} MAE={mae:.4f}")
                metrics.append((mse, mae))
                if first_pred is None:
                    first_pred, first_true = pred, true
                rows.append(
                    {
                        "model": model_name,
                        "horizon": horizon,
                        "seed": seed,
                        "mse": mse,
                        "mae": mae,
                    }
                )
            arr = np.asarray(metrics)
            summary = {
                "model": model_name,
                "horizon": horizon,
                "seed": "mean_std",
                "mse": arr[:, 0].mean(),
                "mae": arr[:, 1].mean(),
                "mse_std": arr[:, 0].std(ddof=1) if len(arr) > 1 else 0.0,
                "mae_std": arr[:, 1].std(ddof=1) if len(arr) > 1 else 0.0,
            }
            rows.append(summary)
            plot_prediction(
                first_true,
                first_pred,
                RESULT_DIR / f"{model_name}_h{horizon}_prediction.png",
                f"{model_name} horizon={horizon}",
            )
            print(
                f"[summary] {model_name} horizon={horizon} "
                f"MSE={summary['mse']:.4f}±{summary['mse_std']:.4f} "
                f"MAE={summary['mae']:.4f}±{summary['mae_std']:.4f}"
            )

    result_path = RESULT_DIR / "metrics.csv"
    pd.DataFrame(rows).to_csv(result_path, index=False)
    print(f"[done] metrics saved to {result_path}")
    print(f"[done] prediction figures saved to {RESULT_DIR}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Household power forecasting experiments.")
    parser.add_argument("--model", choices=["all", "lstm", "transformer", "cnn_transformer"], default="all")
    parser.add_argument("--horizon", choices=["all", "90", "365"], default="all")
    parser.add_argument("--input-len", type=int, default=90)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--use-weather", action="store_true")
    parser.add_argument("--weather-station", default="auto")
    parser.add_argument("--device", default="")
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    run_experiments(parse_args())


'''

python3 script/train_power_forecast.py --model all --horizon all --repeats 5 --epochs 100 --use-weather

'''