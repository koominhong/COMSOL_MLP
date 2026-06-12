"""
single_mlp_app.py — 피하주사 약물동태 예측 앱 (단일 MLP)
==========================================================
single_mlp.py 로 학습한 모델을 불러와 예측하는 Streamlit 앱"

사전 준비: python single_mlp.py 실행 후 outputs_single/ 폴더 생성
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
import keras
from pathlib import Path

BASE_DIR     = Path(__file__).resolve().parent
OUTPUT_DIR   = BASE_DIR / "outputs_single"
CKPT_DIR     = OUTPUT_DIR / "checkpoints"
SCALERS_PATH = OUTPUT_DIR / "scalers.npz"

PARAM_NAMES  = ["Lp_ve", "K", "p_le", "sigma_ve", "sigma_le",
                "p_ve", "D_gel", "k_decay", "kf_m", "kr_m"]
OUTPUT_NAMES = ["c_lymph", "c_vessel", "c_decay", "c_ecm"]
N_PARAMS  = 10
N_OUTPUTS = 4

PARAM_RANGES = {
    "Lp_ve":    (4e-12,  1.6e-11),
    "K":        (1e-16,  1e-13),
    "p_le":     (1e-9,   1e-7),
    "sigma_ve": (0.01,   0.99),
    "sigma_le": (0.01,   0.50),
    "p_ve":     (1e-11,  1e-8),
    "D_gel":    (1e-12,  1e-9),
    "k_decay":  (1e-8,   1e-4),
    "kf_m":     (0.1,    3.0),
    "kr_m":     (2.5,    200.0),
}

DEFAULT_VALUES = np.array([
    8e-12, 1e-15, 1e-8, 0.9, 0.1,
    1e-9, 45e-12, 1.7e-6, 0.48, 4.2,
])

COLORS = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12"]

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def _setup_font():
    candidates = ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]
    available = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rc("font", family=name)
            break
    matplotlib.rc("axes", unicode_minus=False)

_setup_font()


@st.cache_resource
def load_model_and_scalers():
    if not SCALERS_PATH.exists():
        raise FileNotFoundError(
            f"scalers.npz를 찾을 수 없습니다.\n경로: {SCALERS_PATH.resolve()}\n\n"
            "먼저 학습을 실행하세요:\n"
            "  python single_mlp.py"
        )
    sc = np.load(SCALERS_PATH)
    scalers = {
        "param_mean":     sc["param_mean"],
        "param_std":      sc["param_std"],
        "param_log_mask": sc["param_log_mask"].astype(bool),
        "out_mean":       sc["out_mean"],
        "out_std":        sc["out_std"],
        "time_arr":       sc["time_arr"],
    }
    custom_objects = {"silu": tf.nn.silu, "swish": tf.nn.silu}
    p = CKPT_DIR / "model.keras"
    if not p.exists():
        raise FileNotFoundError(f"모델 파일 없음: {p}")
    model = keras.models.load_model(p, compile=False, custom_objects=custom_objects)
    return model, scalers


def preprocess(params, scalers):
    lm = scalers["param_log_mask"]
    pt = params.copy().astype(np.float64)
    pt[lm] = np.log10(np.clip(pt[lm], 1e-300, None))
    return ((pt - scalers["param_mean"]) / scalers["param_std"]).astype(np.float32)


def predict(model, x_scaled, scalers, n_t):
    x = x_scaled.reshape(1, -1)
    p = model(x, training=False).numpy().reshape(n_t, N_OUTPUTS)
    return p * scalers["out_std"] + scalers["out_mean"]


def check_range(params):
    warnings = []
    for name, val in zip(PARAM_NAMES, params):
        lo, hi = PARAM_RANGES[name]
        if val < lo or val > hi:
            warnings.append(f"**{name}** = {val:.3e}  (허용: {lo:.1e} ~ {hi:.1e})")
    return warnings


def plot_combined(pred, time_arr):
    fig, ax = plt.subplots(figsize=(12, 5))
    for k, name in enumerate(OUTPUT_NAMES):
        ax.plot(time_arr, pred[:, k], color=COLORS[k], lw=2.5, label=name)
    ax.set_xlabel("Time (min)", fontsize=12)
    ax.set_ylabel("농도 (%)", fontsize=12)
    ax.set_title("약물동태 예측", fontsize=13, fontweight="bold")
    ax.set_xlim(time_arr.min(), time_arr.max())
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_subplots(pred, time_arr):
    fig, axes = plt.subplots(2, 2, figsize=(14, 7))
    axes = axes.flatten()
    for k, name in enumerate(OUTPUT_NAMES):
        ax = axes[k]
        ax.plot(time_arr, pred[:, k], color=COLORS[k], lw=2.5)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Time (min)", fontsize=10)
        ax.set_ylabel("농도 (%)", fontsize=10)
        ax.set_xlim(time_arr.min(), time_arr.max())
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
    plt.suptitle("구획별 농도-시간 곡선", fontsize=13, y=1.01)
    plt.tight_layout()
    return fig


st.set_page_config(page_title="PK Surrogate — Single MLP", page_icon="💉", layout="wide")
st.title("💉 피하주사 약물동태 예측 모델")
st.markdown("**MLP 단일 모델** 기반 대리모델 | 10개 파라미터 → 4구획 농도-시간 곡선 (0~72시간)")

try:
    model, scalers = load_model_and_scalers()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"로딩 실패: {e}")
    st.stop()

time_arr = scalers["time_arr"]
n_t = len(time_arr)

st.sidebar.header("📋 파라미터 입력")
st.sidebar.markdown("---")
input_params = []
for i, name in enumerate(PARAM_NAMES):
    dv = float(DEFAULT_VALUES[i])
    lo, hi = PARAM_RANGES[name]
    fmt = "%.2e" if (abs(dv) < 1e-3 or abs(dv) > 1e3) else "%.4f"
    val = st.sidebar.number_input(
        label=f"{name}  ({lo:.1e} ~ {hi:.1e})",
        value=dv, format=fmt, key=f"p_{i}",
    )
    input_params.append(val)
st.sidebar.markdown("---")
predict_btn = st.sidebar.button("🔮 예측하기", type="primary", use_container_width=True)

with st.expander("ℹ️ 모델 정보", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("모델", "MLP 단일")
    c2.metric("구조", "[128,256,256,128]")
    c3.metric("Dropout", "0.0  (L2=1e-5)")
    c4.metric("학습 케이스", "381개")

if predict_btn:
    params = np.array(input_params, dtype=np.float64)

    oor = check_range(params)
    if oor:
        st.warning(
            "⚠️ **외삽 경고**: 아래 파라미터가 학습 범위를 벗어났습니다. "
            "예측 신뢰도가 낮을 수 있습니다.\n\n"
            + "\n".join(f"- {w}" for w in oor)
        )

    with st.spinner("예측 중..."):
        x_sc = preprocess(params, scalers)
        pred = predict(model, x_sc, scalers, n_t)

    st.markdown("---")
    st.subheader("📈 72시간 최종값 요약")
    cols = st.columns(4)
    for k, (col, name) in enumerate(zip(cols, OUTPUT_NAMES)):
        col.metric(
            label=name,
            value=f"{pred[-1, k]:.2f}%",
            delta=f"max: {pred[:, k].max():.2f}%",
        )

    st.markdown("---")
    st.subheader("📊 농도-시간 곡선")
    tab1, tab2 = st.tabs(["전체 비교", "구획별 상세"])
    with tab1:
        fig1 = plot_combined(pred, time_arr)
        st.pyplot(fig1); plt.close(fig1)
    with tab2:
        fig2 = plot_subplots(pred, time_arr)
        st.pyplot(fig2); plt.close(fig2)

    st.markdown("---")
    st.subheader("📋 PK 지표")
    rows = []
    for k, name in enumerate(OUTPUT_NAMES):
        curve = pred[:, k]
        rows.append({
            "구획":        name,
            "Cmax (%)":    f"{curve.max():.2f}",
            "Tmax (min)":  f"{time_arr[int(np.argmax(curve))]:.0f}",
            "AUC (%-min)": f"{_trapz(curve, time_arr):.0f}",
            "72hr (%)":    f"{curve[-1]:.2f}",
        })
    st.table(rows)

    with st.expander("🔍 입력 파라미터 확인"):
        st.json({
            name: (f"{val:.3e}" if (abs(val) < 1e-3 or abs(val) > 1e3) else f"{val:.4f}")
            for name, val in zip(PARAM_NAMES, input_params)
        })

else:
    st.info("👈 왼쪽 사이드바에서 파라미터를 입력하고 **예측하기** 버튼을 누르세요.")
    st.markdown("""
    ### 모델 구성
    | 항목 | 값 |
    |------|-----|
    | 구조 | MLP [128, 256, 256, 128], SiLU |
    | Dropout | 0.0 (제거) |
    | L2 | 1e-5 |
    | 손실 | 시간가중 MSE (τ=2000), 보존손실 없음 |
    | 데이터 | 381개 케이스 |
    | Epochs | 1000 (EarlyStopping patience=80) |

    ### 출력 구획
    | 구획 | 설명 |
    |------|------|
    | c_lymph | 림프관 배출 |
    | c_vessel | 혈관 배출 |
    | c_decay | 분해 |
    | c_ecm | 세포외기질 잔류 |

    ### 주의사항
    - 파라미터 입력창 옆에 **허용 범위**가 표시됩니다
    - 범위를 벗어나면 **외삽 경고**가 표시됩니다
    """)

if __name__ == "__main__":
    import os, subprocess, sys
    if os.environ.get("STREAMLIT_RUNNING") != "1":
        env = os.environ.copy()
        env["STREAMLIT_RUNNING"] = "1"
        subprocess.run([sys.executable, "-m", "streamlit", "run", __file__], env=env)