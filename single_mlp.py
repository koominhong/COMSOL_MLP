"""
mlp_single.py — MLP 단일 모델 (최적 설정)
==========================================
설정:
  구조: [128, 256, 256, 128], SiLU
  dropout: 0.0
  l2: 1e-5
  손실: 시간가중 MSE (tau=2000), 보존손실 없음
  epochs: 1000, patience_es=80, patience_lr=30
  입력: 10개 파라미터 (6개 log + StandardScaler)
  출력: 4개 농도 (OutputScaler)

실행: python mlp_single.py
"""

from __future__ import annotations
import os
os.environ["PYTHONHASHSEED"] = "42"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

def set_korean_font():
    candidates = ["AppleGothic", "Malgun Gothic", "NanumGothic",
                  "NanumBarunGothic", "DejaVu Sans"]
    available = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False  

set_korean_font()
from sklearn.metrics import mean_absolute_error, r2_score

import tensorflow as tf
import keras
from keras import layers, callbacks


BASE_DIR   = Path(__file__).resolve().parent
DATA_PATH  = BASE_DIR / "정제_전체_long.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs_single"
CKPT_DIR   = OUTPUT_DIR / "checkpoints"
for d in (OUTPUT_DIR, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED      = 42
N_OUTPUTS = 4
N_PARAMS  = 10

PARAM_NAMES  = ["Lp_ve", "K", "p_le", "sigma_ve", "sigma_le",
                "p_ve", "D_gel", "k_decay", "kf_m", "kr_m"]
OUTPUT_NAMES = ["c_lymph", "c_vessel", "c_decay", "c_ecm"]
LOG_TRANSFORM_PARAMS = {"K", "p_le", "p_ve", "D_gel", "k_decay", "kr_m"}

EXCLUDE_CASES = {304, 312, 313, 317}

VAL_RATIO     = 0.10
TEST_RATIO    = 0.10
STRATIFY_BINS = 5

# === 최적 설정 ===
HIDDEN_DIMS     = [128, 256, 256, 128]
DROPOUT         = 0.0
L2              = 1e-5
TIME_WEIGHT_TAU = 2000.0
EPOCHS          = 1000
BATCH_SIZE      = 16
LEARNING_RATE   = 1e-3
WEIGHT_DECAY    = 1e-5
PATIENCE_ES     = 80  
PATIENCE_LR     = 30


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def load_data(path):
    df = pd.read_excel(path)
    required = {"case", "time_min", *PARAM_NAMES, *OUTPUT_NAMES}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"누락된 컬럼: {missing}")

    if EXCLUDE_CASES:
        before = df["case"].nunique()
        df = df[~df["case"].isin(EXCLUDE_CASES)].copy()
        print(f"  제외된 발산 케이스: {sorted(EXCLUDE_CASES)} ({before}->{df['case'].nunique()})")

    cases = sorted(df["case"].unique())
    n = len(cases)
    ref_t = df[df["case"] == cases[0]].sort_values("time_min")["time_min"].values
    n_t = len(ref_t)

    P = np.zeros((n, N_PARAMS), dtype=np.float64)
    C = np.zeros((n, n_t, N_OUTPUTS), dtype=np.float64)
    for i, c in enumerate(cases):
        sub = df[df["case"] == c].sort_values("time_min")
        if len(sub) != n_t or not np.allclose(sub["time_min"].values, ref_t):
            raise ValueError(f"case {c}: 시간 그리드 불일치")
        P[i] = sub[PARAM_NAMES].iloc[0].values
        C[i] = sub[OUTPUT_NAMES].values

    n_clip = (C < 0).sum()
    if n_clip > 0:
        print(f"  음수 농도 클리핑: {n_clip}개 -> 0 (최소 {C.min():.4f})")
        C = np.clip(C, 0.0, None)

    print(f"  로드 완료: 케이스 {n}개, 시간점 {n_t}개")
    return P, C, ref_t, cases


class ParamScaler:
    def __init__(self):
        self.log_mask_ = np.array([n in LOG_TRANSFORM_PARAMS for n in PARAM_NAMES], dtype=bool)
        self.mean_ = None; self.std_ = None

    def _apply_log(self, X):
        Xt = X.copy().astype(np.float64)
        Xt[:, self.log_mask_] = np.log10(np.clip(Xt[:, self.log_mask_], 1e-300, None))
        return Xt

    def fit(self, X):
        Xt = self._apply_log(X)
        self.mean_ = Xt.mean(0); self.std_ = Xt.std(0) + 1e-12
        return self

    def transform(self, X):     return (self._apply_log(X) - self.mean_) / self.std_
    def fit_transform(self, X): return self.fit(X).transform(X)


class OutputScaler:
    def __init__(self):
        self.mean_ = None; self.std_ = None

    def fit(self, Y):
        Yf = Y.reshape(-1, N_OUTPUTS)
        self.mean_ = Yf.mean(0); self.std_ = Yf.std(0) + 1e-12
        return self

    def transform(self, Y):         return (Y - self.mean_) / self.std_
    def inverse_transform(self, Y): return Y * self.std_ + self.mean_
    def fit_transform(self, Y):     return self.fit(Y).transform(Y)

def split_indices_stratified(params):
    rng = np.random.default_rng(SEED)
    kd = np.log10(np.clip(params[:, PARAM_NAMES.index("k_decay")], 1e-300, None))
    pv = np.log10(np.clip(params[:, PARAM_NAMES.index("p_ve")], 1e-300, None))
    kb = pd.qcut(kd, q=STRATIFY_BINS, labels=False, duplicates="drop")
    pb = pd.qcut(pv, q=STRATIFY_BINS, labels=False, duplicates="drop")
    st = kb * (STRATIFY_BINS + 1) + pb

    tr, va, te = [], [], []
    for s in np.unique(st):
        idx = np.where(st == s)[0]
        rng.shuffle(idx)
        n = len(idx)
        nt = max(1, round(n * TEST_RATIO))
        nv = max(1, round(n * VAL_RATIO))
        if n - nt - nv < 1:
            tr.extend(idx.tolist()); continue
        te.extend(idx[:nt].tolist())
        va.extend(idx[nt:nt + nv].tolist())
        tr.extend(idx[nt + nv:].tolist())

    tr, va, te = np.array(tr), np.array(va), np.array(te)
    print(f"  stratified split: train={len(tr)}, val={len(va)}, test={len(te)}")
    return tr, va, te


def make_time_weighted_loss(time_arr, n_t):
    w = np.exp(-time_arr / TIME_WEIGHT_TAU)
    w = (w / w.mean()).astype(np.float32)
    tw = tf.constant(w.reshape(1, n_t, 1), dtype=tf.float32)

    @tf.function
    def loss_fn(y_true, y_pred):
        yt = tf.reshape(y_true, (-1, n_t, N_OUTPUTS))
        yp = tf.reshape(y_pred, (-1, n_t, N_OUTPUTS))
        return tf.reduce_mean(tf.square(yt - yp) * tw)
    return loss_fn


def build_mlp(n_t):
    inp = keras.Input(shape=(N_PARAMS,), name="params")
    x = inp
    for h in HIDDEN_DIMS:
        x = layers.Dense(h, kernel_regularizer=keras.regularizers.l2(L2) if L2 > 0 else None)(x)
        x = layers.Activation(tf.nn.silu)(x)
        if DROPOUT > 0:
            x = layers.Dropout(DROPOUT)(x)
    out = layers.Dense(n_t * N_OUTPUTS, activation="linear", name="curve")(x)
    return keras.Model(inp, out, name="MLP_single")


def evaluate(y_true, y_pred):
    case_mae = np.abs(y_true - y_pred).mean(axis=(1, 2))
    per = {name: float(mean_absolute_error(y_true[..., k].reshape(-1),
                                           y_pred[..., k].reshape(-1)))
           for k, name in enumerate(OUTPUT_NAMES)}
    return {
        "MAE_overall": float(mean_absolute_error(y_true.reshape(-1), y_pred.reshape(-1))),
        "R2_overall":  float(r2_score(y_true.reshape(-1), y_pred.reshape(-1))),
        "case_MAE_mean": float(case_mae.mean()),
        "case_MAE_max":  float(case_mae.max()),
        "case_MAE_p90":  float(np.percentile(case_mae, 90)),
        "case_MAE_std":  float(case_mae.std()),
        "per_compartment_MAE": per,
    }


def plot_loss_curve(history, save_path):
    tr_loss  = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs   = np.arange(1, len(val_loss) + 1)

    best_ep  = int(np.argmin(val_loss)) + 1
    best_val = min(val_loss)
    total_ep = len(val_loss)  

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle("MLP 학습 손실 곡선", fontsize=14, fontweight="bold", y=1.01)

    ax = axes[0]
    ax.plot(epochs, tr_loss,  label="Train loss", color="#2E5C8A", linewidth=1.8)
    ax.plot(epochs, val_loss, label="Val loss",   color="#C62828", linewidth=1.8)
    ax.axvline(best_ep, color="#C62828", linestyle="--", linewidth=1.2, alpha=0.7,
               label=f"Best val (ep {best_ep})")

    if total_ep < 1000:  
        ax.axvline(total_ep, color="gray", linestyle=":", linewidth=1.2, alpha=0.8,
                   label=f"Early stop (ep {total_ep})")
    ax.scatter([best_ep], [best_val], color="#C62828", zorder=5, s=60)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss (시간가중 MSE)", fontsize=11)
    ax.set_title("Train vs Val Loss", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    skip = max(1, len(epochs) // 10)  
    ax2.plot(epochs[skip:], val_loss[skip:], color="#C62828", linewidth=1.8, label="Val loss")
    ax2.axvline(best_ep, color="#C62828", linestyle="--", linewidth=1.2, alpha=0.7,
                label=f"Best: ep {best_ep}\n({best_val:.5f})")
    if total_ep < 1000:
        ax2.axvline(total_ep, color="gray", linestyle=":", linewidth=1.2, alpha=0.8,
                    label=f"Early stop: ep {total_ep}")
    ax2.scatter([best_ep], [best_val], color="#C62828", zorder=5, s=60)
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Val Loss", fontsize=11)
    ax2.set_title("Val Loss 확대 (초반 제외)", fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  손실 그래프 저장: {save_path}")


def main():
    print("=" * 60)
    print("  MLP 단일 모델 학습 (dropout=0, l2=1e-5, epochs=1000)")
    print("=" * 60)

    print("\n[1] 데이터 로드")
    params, curves, time_arr, cases = load_data(DATA_PATH)
    n_t = len(time_arr)

    print("\n[2] 분할")
    itr, iva, ite = split_indices_stratified(params)

    print("\n[3] 스케일링")
    ps = ParamScaler()
    X_tr = ps.fit_transform(params[itr]).astype(np.float32)
    X_va = ps.transform(params[iva]).astype(np.float32)
    X_te = ps.transform(params[ite]).astype(np.float32)

    osc = OutputScaler()
    osc.fit(curves[itr])
    Y_tr = osc.transform(curves[itr]).reshape(len(itr), -1).astype(np.float32)
    Y_va = osc.transform(curves[iva]).reshape(len(iva), -1).astype(np.float32)
    Y_te_raw = curves[ite]

    loss_fn = make_time_weighted_loss(time_arr, n_t)

    print("\n[4] 학습")
    set_seed(SEED)
    model = build_mlp(n_t)
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE, weight_decay=WEIGHT_DECAY),
        loss=loss_fn, metrics=["mae"],
    )
    ckpt = CKPT_DIR / "model.keras"
    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE_ES,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=PATIENCE_LR, min_lr=1e-7, verbose=1),
        callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss",
                                  save_best_only=True, verbose=0),
    ]
    import time
    start = time.time()
    h = model.fit(X_tr, Y_tr, validation_data=(X_va, Y_va),
                  epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cbs, verbose=1)
    elapsed = time.time() - start
    ep = len(h.history["val_loss"])
    print(f"\n  epochs={ep}, best val_loss={min(h.history['val_loss']):.5f}")
    print(f"  총 소요시간: {elapsed:.1f}초 ({elapsed/60:.1f}분), 에포크당 평균: {elapsed/ep:.1f}초")

    print("\n[5] 평가")
    pred = osc.inverse_transform(model.predict(X_te, verbose=0).reshape(-1, n_t, N_OUTPUTS))
    metrics = evaluate(Y_te_raw, pred)
    print(f"\n  [전체] MAE={metrics['MAE_overall']:.3f}%  R2={metrics['R2_overall']:.4f}")
    print(f"  [케이스] 평균={metrics['case_MAE_mean']:.3f}%  최대={metrics['case_MAE_max']:.3f}%  "
          f"p90={metrics['case_MAE_p90']:.3f}%  std={metrics['case_MAE_std']:.3f}")
    print(f"  [구획별 MAE]")
    for name, v in metrics["per_compartment_MAE"].items():
        print(f"    {name:<10}: {v:.3f}%")

    print("\n[6] 저장")
    plot_loss_curve(h, OUTPUT_DIR / "loss_curve.png")
    np.savez(OUTPUT_DIR / "scalers.npz",
             param_mean=ps.mean_, param_std=ps.std_, param_log_mask=ps.log_mask_,
             out_mean=osc.mean_, out_std=osc.std_, time_arr=time_arr)

    print(f"\n  저장: {OUTPUT_DIR}/ (metrics.json, scalers.npz, loss_curve.png, checkpoints/model.keras)")
    print("\n완료.")


if __name__ == "__main__":
    main()