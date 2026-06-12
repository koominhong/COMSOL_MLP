"""
cinn_app.py — 역방향 예측 앱 (최종농도 → 파라미터 분포)
========================================================
72시간 최종 농도 4개를 입력하면, 그 값을 만들 수 있는
파라미터 10개의 분포(범위)를 출력한다.

사전 준비:
  python cinn_final.py      → outputs_cinn_final/ 생성
  (resimulation 검증을 쓰려면 mlp_single.py 또는 mlp_kfold.py도 학습)

실행: streamlit run cinn_app.py
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from pathlib import Path

BASE_DIR    = Path(__file__).resolve().parent
CINN_DIR    = BASE_DIR / "outputs_cinn_final"
MLP_SINGLE  = BASE_DIR / "outputs_single"
MLP_KFOLD   = BASE_DIR / "outputs_kfold" / "folds"

PARAM_NAMES  = ["Lp_ve", "K", "p_le", "sigma_ve", "sigma_le",
                "p_ve", "D_gel", "k_decay", "kf_m", "kr_m"]
OUTPUT_NAMES = ["c_lymph", "c_vessel", "c_decay", "c_ecm"]
LOG_TRANSFORM_PARAMS = {"K", "p_le", "p_ve", "D_gel", "k_decay", "kr_m"}
N_PARAMS = 10
COND_DIM = 4
N_BLOCKS = 8
HIDDEN   = 128

IDENTIFIABILITY = {
    "k_decay": "high", "p_ve": "high",
    "D_gel": "low", "Lp_ve": "low", "sigma_ve": "low", "p_le": "low",
    "K": "low", "kr_m": "low", "kf_m": "low", "sigma_le": "low",
}
ID_LABEL = {"high": "✅ 식별 가능", "low": "❌ 범위만"}
ID_COLOR = {"high": "#2ecc71", "low": "#e74c3c"}

PARAM_RANGES = {
    "Lp_ve": (4e-12, 1.6e-11), "K": (1e-16, 1e-13), "p_le": (1e-9, 1e-7),
    "sigma_ve": (0.01, 0.99), "sigma_le": (0.01, 0.50), "p_ve": (1e-11, 1e-8),
    "D_gel": (1e-12, 1e-9), "k_decay": (1e-8, 1e-4), "kf_m": (0.1, 3.0),
    "kr_m": (2.5, 200.0),
}

N_SAMPLES = 500
RESIM_TOL = 2.0
RESIM_KEEP_FRAC = 0.3
MONO_TOL = 1.0
MASS_TOL = 5.0


def _setup_font():
    candidates = ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]
    available = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rc("font", family=name); break
    matplotlib.rc("axes", unicode_minus=False)

_setup_font()


# ── cINN 모델 정의 (학습 코드와 동일) ──
class CondCoupling(nn.Module):
    def __init__(self, d, cond, hidden=HIDDEN, clamp=2.0):
        super().__init__()
        self.half = d // 2; self.rest = d - self.half; self.clamp = clamp
        self.net = nn.Sequential(
            nn.Linear(self.half + cond, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, self.rest * 2))
    def _clamp(self, s): return self.clamp * 0.636 * torch.atan(s / self.clamp)
    def forward(self, x, c, rev=False):
        x1, x2 = x[:, :self.half], x[:, self.half:]
        s, t = self.net(torch.cat([x1, c], 1)).chunk(2, 1)
        s = self._clamp(s)
        if not rev:
            y2 = x2 * torch.exp(s) + t; ld = s.sum(1)
        else:
            y2 = (x2 - t) * torch.exp(-s); ld = -s.sum(1)
        return torch.cat([x1, y2], 1), ld

class cINN(nn.Module):
    def __init__(self, d=N_PARAMS, cond=COND_DIM, n_blocks=N_BLOCKS):
        super().__init__()
        self.blocks = nn.ModuleList([CondCoupling(d, cond) for _ in range(n_blocks)])
        for k in range(n_blocks):
            p = torch.randperm(d)
            self.register_buffer(f"perm_{k}", p)
            self.register_buffer(f"inv_{k}", torch.argsort(p))
        self.n_blocks = n_blocks
    def forward(self, x, c, rev=False):
        ld = x.new_zeros(x.shape[0])
        if not rev:
            for k, b in enumerate(self.blocks):
                x = x[:, getattr(self, f"perm_{k}")]; x, l = b(x, c); ld = ld + l
            return x, ld
        for k in reversed(range(self.n_blocks)):
            x, l = self.blocks[k](x, c, rev=True)
            x = x[:, getattr(self, f"inv_{k}")]; ld = ld + l
        return x, ld


class ParamScaler:
    def __init__(self, mean, std, log_mask):
        self.mean_, self.std_, self.log_mask = mean, std, log_mask
    def inverse(self, Xn):
        Xt = Xn * self.std_ + self.mean_
        Xt[:, self.log_mask] = 10.0 ** Xt[:, self.log_mask]
        return Xt


@st.cache_resource
def load_cinn():
    if not (CINN_DIR / "cinn_final.pt").exists():
        raise FileNotFoundError(
            f"cINN 모델이 없습니다.\n경로: {CINN_DIR.resolve()}\n\n"
            "먼저 학습하세요:\n  python cinn_final.py")
    sc = np.load(CINN_DIR / "cinn_final_scalers.npz")
    model = cINN()
    model.load_state_dict(torch.load(CINN_DIR / "cinn_final.pt", weights_only=True))
    model.eval()
    ps = ParamScaler(sc["param_mean"], sc["param_std"], sc["param_log_mask"].astype(bool))
    cond_mean, cond_std = sc["cond_mean"], sc["cond_std"]
    ref_t = sc["ref_t"]
    return model, ps, cond_mean, cond_std, ref_t


@st.cache_resource
def load_mlp_forward(n_t):
    """resimulation 검증용 (옵션). 없으면 None."""
    try:
        import tensorflow as tf
        import keras
        from keras import layers
    except Exception:
        return None
    HID = [128, 256, 256, 128]; L2 = 1e-5
    def build():
        inp = keras.Input(shape=(N_PARAMS,)); x = inp
        for h in HID:
            x = layers.Dense(h, kernel_regularizer=keras.regularizers.l2(L2))(x)
            x = layers.Activation(tf.nn.silu)(x)
        return keras.Model(inp, layers.Dense(n_t * 4, activation="linear")(x))
    if (MLP_SINGLE / "scalers.npz").exists() and \
       (MLP_SINGLE / "checkpoints" / "model.keras").exists():
        sc = np.load(MLP_SINGLE / "scalers.npz")
        model = keras.models.load_model(
            MLP_SINGLE / "checkpoints" / "model.keras", compile=False,
            custom_objects={"silu": tf.nn.silu, "swish": tf.nn.silu})
    else:
        fold1 = MLP_KFOLD / "fold1"
        if not (fold1 / "scalers.npz").exists():
            return None
        sc = np.load(fold1 / "scalers.npz")
        model = build(); model.load_weights(str(fold1 / "model.weights.h5"))
    pm, psd = sc["param_mean"], sc["param_std"]
    lm = sc["param_log_mask"].astype(bool); om, osd = sc["out_mean"], sc["out_std"]
    def fn(params):
        Xt = params.copy().astype(np.float64)
        Xt[:, lm] = np.log10(np.clip(Xt[:, lm], 1e-300, None))
        Xn = ((Xt - pm) / psd).astype(np.float32)
        return model(Xn, training=False).numpy().reshape(-1, n_t, 4) * osd + om
    return fn


def physics_ok(curves):
    lym, ves, dec, ecm = [curves[..., k] for k in range(4)]
    inc = (np.diff(lym, 1).min(1) > -MONO_TOL) & (np.diff(ves, 1).min(1) > -MONO_TOL) & \
          (np.diff(dec, 1).min(1) > -MONO_TOL)
    dec_ok = np.diff(ecm, 1).max(1) < MONO_TOL
    mass = np.abs(curves.sum(2) - 100.0).max(1) < MASS_TOL
    return inc & dec_ok & mass


def infer(model, ps, cond_mean, cond_std, final_conc, predict_fn, n_t):
    cond = ((final_conc - cond_mean) / cond_std).astype(np.float32)
    with torch.no_grad():
        c = torch.tensor(cond).unsqueeze(0).repeat(N_SAMPLES, 1)
        z = torch.randn(N_SAMPLES, N_PARAMS)
        cand_n, _ = model(z, c, rev=True)
    cand_n = cand_n.numpy()
    cand_p = ps.inverse(cand_n)

    resim_info = None
    if predict_fn is not None:
        curves = predict_fn(cand_p)
        pred_final = curves[:, -1, :]
        fmae = np.abs(pred_final - final_conc[None]).mean(1)
        phys = physics_ok(curves)
        valid = np.where(phys)[0]
        if len(valid) > 0:
            order = valid[np.argsort(fmae[valid])]
            n_keep = max(int(N_SAMPLES * RESIM_KEEP_FRAC), int((phys & (fmae <= RESIM_TOL)).sum()))
            keep = np.zeros(N_SAMPLES, dtype=bool); keep[order[:n_keep]] = True
        else:
            keep = np.zeros(N_SAMPLES, dtype=bool)
        resim_info = {"n_valid": int(phys.sum()), "n_keep": int(keep.sum()),
                      "best_curve": curves[np.argmin(fmae)] if len(fmae) else None}
    else:
        keep = np.ones(N_SAMPLES, dtype=bool)
    return cand_p, cand_n, keep, resim_info


def plot_param_dist(cand_p, keep):
    X = cand_p[keep] if keep.sum() > 0 else cand_p
    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    axes = axes.flatten()
    for j, name in enumerate(PARAM_NAMES):
        ax = axes[j]; v = X[:, j]
        idlv = IDENTIFIABILITY[name]
        lo, hi = PARAM_RANGES[name]
        logp = name in LOG_TRANSFORM_PARAMS
        vv = np.log10(np.clip(v, 1e-300, None)) if logp else v
        ax.hist(vv, bins=30, color=ID_COLOR[idlv], alpha=0.7)
        med = np.median(vv)
        ax.axvline(med, color="black", linestyle="--", linewidth=1.2)
        ax.set_title(f"{name}\n{ID_LABEL[idlv]}", fontsize=10,
                     color=ID_COLOR[idlv], fontweight="bold")
        ax.set_xlabel("log10" if logp else "value", fontsize=8)
        ax.tick_params(labelsize=7)
    plt.tight_layout()
    return fig


st.set_page_config(page_title="PK Inverse — cINN", page_icon="🔄", layout="wide")
st.title("🔄 피하주사 약물동태 역방향 예측")
st.markdown("**최종 농도 4개 → 파라미터 분포** | cINN 기반 | "
            "식별 가능 파라미터는 좁게, 불가능한 것은 범위로 출력")

try:
    model, ps, cond_mean, cond_std, ref_t = load_cinn()
    n_t = len(ref_t)
except FileNotFoundError as e:
    st.error(str(e)); st.stop()
except Exception as e:
    st.error(f"로딩 실패: {e}"); st.stop()

predict_fn = load_mlp_forward(n_t)

st.sidebar.header("📋 72시간 최종 농도 입력 (%)")
st.sidebar.markdown("물리 규칙: 림프·혈관·분해는 증가, ECM은 감소, 총합 ≈ 100%")
st.sidebar.markdown("---")
defaults = [40.0, 5.0, 50.0, 5.0]
finals = []
for i, name in enumerate(OUTPUT_NAMES):
    v = st.sidebar.number_input(f"{name} (%)", value=defaults[i],
                                min_value=0.0, max_value=100.0, step=1.0, key=f"f_{i}")
    finals.append(v)
total = sum(finals)
st.sidebar.markdown(f"**총합: {total:.1f}%**")
if abs(total - 100.0) > MASS_TOL:
    st.sidebar.warning(f"⚠️ 총합이 100%에서 {abs(total-100):.1f}%p 벗어남. "
                       "물리적으로 비현실적일 수 있습니다.")
st.sidebar.markdown("---")
run = st.sidebar.button("🔄 역추정 실행", type="primary", use_container_width=True)

with st.expander("ℹ️ 모델 정보 / 식별성", expanded=False):
    st.markdown("""
    **cINN (조건부 가역신경망)** 이 최종농도→파라미터를 학습합니다.
    같은 농도를 만드는 파라미터가 여럿이므로(역문제), 단일 값이 아닌 **분포**를 출력합니다.

    | 식별성 | 파라미터 | 의미 |
    |--------|---------|------|
    | ✅ 식별 가능 | k_decay, p_ve | 농도가 거의 결정 → 좁은 분포 |
    | ❌ 범위만 | 나머지 8개 | 농도에 흔적 적음 → 넓은 분포 |
    """)

if run:
    final_conc = np.array(finals, dtype=np.float64)
    with st.spinner("역추정 중..."):
        cand_p, cand_n, keep, resim = infer(
            model, ps, cond_mean, cond_std, final_conc, predict_fn, n_t)

    if resim is not None:
        if resim["n_keep"] == 0:
            st.error("⚠️ 물리 규칙을 만족하는 파라미터를 찾지 못했습니다. "
                     "입력 농도가 물리적으로 불가능한 조합일 수 있습니다.")
        else:
            st.success(f"✅ resimulation 검증 통과: "
                       f"{N_SAMPLES}개 중 물리규칙 만족 {resim['n_valid']}개, "
                       f"최종 채택 {resim['n_keep']}개")
    else:
        st.info("ℹ️ MLP 순방향 모델이 없어 resimulation 검증을 건너뜁니다 "
                "(cINN 단독 출력). 검증을 원하면 mlp_single.py를 학습하세요.")

    st.markdown("---")
    st.subheader("📊 파라미터 추정 결과")
    X = cand_p[keep] if keep.sum() > 0 else cand_p
    rows = []
    for j, name in enumerate(PARAM_NAMES):
        v = X[:, j]
        idlv = IDENTIFIABILITY[name]
        rows.append({
            "파라미터": name,
            "식별성": ID_LABEL[idlv],
            "중앙값": f"{np.median(v):.3e}",
            "5%": f"{np.percentile(v, 5):.3e}",
            "95%": f"{np.percentile(v, 95):.3e}",
        })
    st.table(rows)
    st.caption("✅ 식별 가능: 중앙값을 신뢰. ❌ 범위만: 5~95% 구간 안의 값이면 동일 농도 재현 가능.")

    st.markdown("---")
    st.subheader("📈 파라미터 분포")
    fig = plot_param_dist(cand_p, keep)
    st.pyplot(fig); plt.close(fig)

    if resim is not None and resim["best_curve"] is not None:
        st.markdown("---")
        st.subheader("🔍 검증: 최적 후보의 재현 곡선")
        st.caption("추정 파라미터 중 입력 최종값을 가장 잘 재현하는 후보의 전체 곡선")
        bc = resim["best_curve"]
        fig2, ax = plt.subplots(figsize=(12, 5))
        colors = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12"]
        for k, name in enumerate(OUTPUT_NAMES):
            ax.plot(ref_t, bc[:, k], color=colors[k], lw=2, label=name)
            ax.scatter([ref_t[-1]], [final_conc[k]], color=colors[k],
                       s=80, zorder=5, edgecolor="black",
                       label=f"{name} 입력값" if k == 0 else None)
        ax.set_xlabel("Time (min)"); ax.set_ylabel("농도 (%)")
        ax.set_title("재현 곡선 (점=입력한 최종값)", fontweight="bold")
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
        st.pyplot(fig2); plt.close(fig2)

else:
    st.info("👈 왼쪽에서 72시간 최종 농도 4개를 입력하고 **역추정 실행**을 누르세요.")
    st.markdown("""
    ### 작동 방식
    1. 최종 농도 4개 입력
    2. cINN이 가능한 파라미터 조합 500개 생성
    3. 각 조합을 순방향 모델(MLP)에 넣어 전체 곡선 재생성
    4. 물리 규칙(단조성·총합) + 최종값 일치하는 조합만 채택
    5. 채택된 조합으로 파라미터별 분포 출력

    ### 결과 해석
    - **✅ 식별 가능** (k_decay, p_ve): 중앙값이 실제값에 가까움
    - **❌ 범위만** (나머지): 5~95% 범위 안의 어떤 값이든 같은 농도를 만듦
    """)

if __name__ == "__main__":
    import os, subprocess, sys
    if os.environ.get("STREAMLIT_RUNNING") != "1":
        env = os.environ.copy(); env["STREAMLIT_RUNNING"] = "1"
        subprocess.run([sys.executable, "-m", "streamlit", "run", __file__], env=env)
