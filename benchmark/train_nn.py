"""
神经网络预测器训练脚本。

用法:
    python -m benchmark.train_nn                      # 训练所有模型
    python -m benchmark.train_nn --model LSTM         # 只训练 LSTM
    python -m benchmark.train_nn --epochs 100         # 自定义轮数
"""

import argparse
import sys
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.data_loader import load_mat, split_train_test
from models.sequence_buffer import create_training_samples
from models.lstm import LSTMPredictorModel, DEVICE
from models.mlp import MLPPredictorModel

DEFAULT_DATA = (
    "C:/Users/Administrator/Desktop/远程驾驶/yuancheng_test/test_mat/data_with_time.mat"
)
MODEL_DIR = PROJECT_ROOT / "models" / "trained"
BATCH_SIZE = 256


def prepare_data(data_path: str, seq_len: int = 20):
    """加载数据并生成训练/验证集"""
    print(f"加载数据: {data_path}")
    data = load_mat(data_path, undo_double=True)

    train, val = split_train_test(data, train_ratio=0.8)
    print(f"训练集: {len(train)}, 验证集: {len(val)}")

    delays_ms = [10, 20, 30, 40, 50, 60, 80, 100, 150]

    print("生成训练样本...")
    X_train, d_train, y_train = create_training_samples(
        train, seq_len=seq_len, delays_ms=delays_ms, max_samples=30000
    )
    print("生成验证样本...")
    X_val, d_val, y_val = create_training_samples(
        val, seq_len=seq_len, delays_ms=delays_ms, max_samples=5000
    )

    print(f"X_train: {X_train.shape}, d_train: {d_train.shape}, y_train: {y_train.shape}")
    print(f"X_val: {X_val.shape}, d_val: {d_val.shape}, y_val: {y_val.shape}")

    return X_train, d_train, y_train, X_val, d_val, y_val


def normalize(X_train, y_train, X_val, y_val):
    """计算并应用归一化"""
    # 用训练集统计量
    # X: (N, seq_len, 10) → 展平统计
    x_flat = X_train.reshape(-1, X_train.shape[-1])
    x_mean = x_flat.mean(axis=0)
    x_std = x_flat.std(axis=0)

    # 安全处理零标准差
    x_std_safe = np.where(x_std < 1e-8, 1.0, x_std)

    X_train_norm = (X_train - x_mean) / x_std_safe
    X_val_norm = (X_val - x_mean) / x_std_safe

    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)
    y_std_safe = np.where(y_std < 1e-8, 1.0, y_std)
    y_train_norm = (y_train - y_mean) / y_std_safe
    y_val_norm = (y_val - y_mean) / y_std_safe

    return X_train_norm, y_train_norm, X_val_norm, y_val_norm, x_mean, x_std_safe, y_mean, y_std_safe


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad()
        loss = _forward_batch(model, batch, criterion)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    for batch in loader:
        loss = _forward_batch(model, batch, criterion)
        total_loss += loss.item()
    return total_loss / len(loader)


def _forward_batch(model, batch, criterion):
    """前向传播，兼容 LSTM 和 MLP 的不同输入格式"""
    # LSTM: 输入 (X, delay)
    # MLP:  输入 (X_flat)
    if isinstance(model, LSTMPredictorModel):
        x = batch[0].to(DEVICE)   # (B, seq, 10)
        d = batch[1].to(DEVICE)   # (B, 1)
        y = batch[2].to(DEVICE)   # (B, 10)
        pred = model(x, d)
    else:
        # MLP: 拼接最后一帧状态 + delay
        x_last = batch[0][:, -1, :].to(DEVICE)  # (B, 10)
        d = batch[1].to(DEVICE)                  # (B, 1)
        y = batch[2].to(DEVICE)
        inp = torch.cat([x_last, d], dim=-1)     # (B, 11)
        pred = model(inp)
    return criterion(pred, y)


def train_model(
    model: nn.Module,
    model_name: str,
    X_train, d_train, y_train,
    X_val, d_val, y_val,
    epochs: int = 50,
    lr: float = 1e-3,
):
    """训练单个模型"""
    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(d_train),
        torch.from_numpy(y_train),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(d_val),
        torch.from_numpy(y_val),
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss = validate(model, val_loader, criterion)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}  "
                  f"train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

        if patience_counter >= 10:
            print(f"  早停于 epoch {epoch+1}")
            break

    return best_val_loss


def main():
    parser = argparse.ArgumentParser(description="训练 NN 预测器")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--model", default="all", choices=["all", "LSTM", "MLP"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seq-len", type=int, default=20, help="LSTM 序列长度")
    parser.add_argument("--output", default=str(MODEL_DIR))
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 准备数据
    X_train, d_train, y_train, X_val, d_val, y_val = prepare_data(
        args.data, seq_len=args.seq_len
    )

    # 2. 归一化
    X_train_n, y_train_n, X_val_n, y_val_n, x_mean, x_std, y_mean, y_std = normalize(
        X_train, y_train, X_val, y_val
    )

    # 保存归一化参数
    norm_params = {
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
    }
    with open(MODEL_DIR / "norm_params.pkl", "wb") as f:
        pickle.dump(norm_params, f)

    # 3. 训练
    models_to_train = []
    if args.model in ("all", "MLP"):
        models_to_train.append(("MLP", MLPPredictorModel(input_dim=11)))
    if args.model in ("all", "LSTM"):
        models_to_train.append(("LSTM", LSTMPredictorModel(input_dim=10)))

    for name, model in models_to_train:
        print(f"\n{'='*50}")
        print(f"训练 {name}")
        print(f"{'='*50}")
        model = model.to(DEVICE)

        val_loss = train_model(
            model, name,
            X_train_n, d_train, y_train_n,
            X_val_n, d_val, y_val_n,
            epochs=args.epochs,
        )
        print(f"{name} 最佳验证损失: {val_loss:.6f}")

        # 保存
        save_path = MODEL_DIR / f"{name.lower()}_predictor.pt"
        torch.save(model.state_dict(), str(save_path))
        print(f"模型已保存: {save_path}")

    print(f"\n完成！模型保存在: {MODEL_DIR}")


if __name__ == "__main__":
    main()
