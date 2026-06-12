"""
cinn_final.py — cINN 역방향 예측 (최종농도 4개 → 파라미터 분포)
================================================================
72시간 최종 농도 4개(c_lymph, c_vessel, c_decay, c_ecm)만 입력하면,
그 값을 만들 수 있는 파라미터 10개의 분포(범위)를 출력한다.

식별성 (최종값 기준, 사전 진단):
  ✅ k_decay (R²0.99), p_ve (R²0.93)  — 좁게 추정
  ❌ 나머지 8개                        — 범위로만 표현 (D_gel은 곡선 전체가 필요)

원리:
  1. cINN: condition=최종농도4 ↔ 파라미터10 을 가역 학습
  2. 추론: latent z 샘플 → 파라미터 후보 → 분포
  3. resimulation: 후보를 MLP 순방향에 넣어 전체곡선 생성,
     (a) 최종값이 입력과 일치 (b) 물리규칙 만족 하는 후보만 채택
     물리규칙: lymph/vessel/decay 단조증가, ecm 단조감소, 총합≈100%

실행: python cinn_final.py
"""

from __future__ import annotations
import os
os.environ["PYTHONHASHSEED"] = "42"

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn


# ─────────────────────────────────────────────
# 0. 설정
# ─────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
DATA_PATH  = BASE_DIR / "정제_전체_long.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs_cinn_final"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MLP_SINGLE_DIR = BASE_DIR / "outputs_single"
MLP_KFOLD_DIR  = BASE_DIR / "outputs_kfold" / "folds"

SEED = 42
PARAM_NAMES  = ["Lp_ve", "K", "p_le", "sigma_ve", "sigma_le",
                "p_ve", "D_gel", "k_decay", "kf_m", "kr_m"]
OUTPUT_NAMES = ["c_lymph", "c_vessel", "c_decay", "c_ecm"]
LOG_TRANSFORM_PARAMS = {"K", "p_le", "p_ve", "D_gel", "k_decay", "kr_m"}
EXCLUDE_CASES = {304, 312, 313, 317}

IDENTIFIABILITY = {
    "k_decay": "high", "p_ve": "high",
    "D_gel": "low", "Lp_ve": "low", "sigma_ve": "low", "p_le": "low",
    "K": "low", "kr_m": "low", "kf_m": "low", "sigma_le": "low",
}

N_PARAMS  = 10
COND_DIM  = 4          # 최종농도 4개 (condition)
N_BLOCKS  = 8
HIDDEN    = 128

EPOCHS        = 800
BATCH_SIZE    = 32
LR            = 5e-4
WEIGHT_DECAY  = 1e-5
TEST_RATIO    = 0.15
PATIENCE      = 100
GRAD_CLIP     = 1.0

N_SAMPLES        = 500
RESIM_VALIDATE   = True
RESIM_TOL        = 2.0     # 최종값 MAE(%) 이내
RESIM_KEEP_FRAC  = 0.3
# 물리 규칙 검증
MONO_TOL         = 1.0     # 단조성 위반 허용치 (%)
MASS_TOL         = 5.0     # 총합 100%에서 벗어남 허용치 (%)


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ─────────────────────────────────────────────
# 1. 데이터
# ─────────────────────────────────────────────
def load_data():
    df = pd.read_excel(DATA_PATH)
    required = {"case", "time_min", *PARAM_NAMES, *OUTPUT_NAMES}
    if required - set(df.columns):
        raise ValueError(f"누락 컬럼: {required - set(df.columns)}")
    if EXCLUDE_CASES:
        df = df[~df["case"].isin(EXCLUDE_CASES)].copy()
    cases = sorted(df["case"].unique())
    ref_t = df[df["case"] == cases[0]].sort_values("time_min")["time_min"].values
    n_t = len(ref_t)
    P = np.zeros((len(cases), N_PARAMS)); C = np.zeros((len(cases), n_t, 4))
    for i, c in enumerate(cases):
        sub = df[df["case"] == c].sort_values("time_min")
        if len(sub) != n_t or not np.allclose(sub["time_min"].values, ref_t):
            raise ValueError(f"case {c}: 시간 그리드 불일치")
        P[i] = sub[PARAM_NAMES].iloc[0].values
        C[i] = sub[OUTPUT_NAMES].values
    C = np.clip(C, 0.0, None)
    print(f"  로드: {len(cases)}개 케이스, {n_t}개 시점")
    return P, C, ref_t, cases


# ─────────────────────────────────────────────
# 2. 스케일러
# ─────────────────────────────────────────────
class ParamScaler:
    def __init__(self):
        self.log_mask = np.array([n in LOG_TRANSFORM_PARAMS for n in PARAM_NAMES], dtype=bool)
        self.mean_ = self.std_ = None
    def _log(self, X):
        Xt = X.copy().astype(np.float64)
        Xt[:, self.log_mask] = np.log10(np.clip(Xt[:, self.log_mask], 1e-300, None))
        return Xt
    def fit(self, X): Xt=self._log(X); self.mean_=Xt.mean(0); self.std_=Xt.std(0)+1e-12; return self
    def transform(self, X): return ((self._log(X)-self.mean_)/self.std_).astype(np.float32)
    def inverse(self, Xn):
        Xt = Xn*self.std_ + self.mean_
        Xt[:, self.log_mask] = 10.0**Xt[:, self.log_mask]
        return Xt
    def fit_transform(self, X): return self.fit(X).transform(X)


class CondScaler:
    """최종농도 4개 표준화."""
    def __init__(self): self.mean_=self.std_=None
    def fit(self, F): self.mean_=F.mean(0); self.std_=F.std(0)+1e-12; return self
    def transform(self, F): return ((F-self.mean_)/self.std_).astype(np.float32)
    def fit_transform(self, F): return self.fit(F).transform(F)


def final_conc(C):
    """곡선 (n,42,4) → 최종농도 (n,4)."""
    return C[:, -1, :].astype(np.float64)


# ─────────────────────────────────────────────
# 3. cINN
# ─────────────────────────────────────────────
class CondCoupling(nn.Module):
    def __init__(self, d, cond, hidden=HIDDEN, clamp=2.0):
        super().__init__()
        self.half = d // 2; self.rest = d - self.half; self.clamp = clamp
        self.net = nn.Sequential(
            nn.Linear(self.half + cond, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, self.rest * 2))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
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
        ld_tot = x.new_zeros(x.shape[0])
        if not rev:
            for k, b in enumerate(self.blocks):
                x = x[:, getattr(self, f"perm_{k}")]
                x, ld = b(x, c); ld_tot = ld_tot + ld
            return x, ld_tot
        for k in reversed(range(self.n_blocks)):
            x, ld = self.blocks[k](x, c, rev=True)
            x = x[:, getattr(self, f"inv_{k}")]; ld_tot = ld_tot + ld
        return x, ld_tot


def nll_loss(z, log_det):
    return (0.5 * (z ** 2).sum(1) - log_det).mean()


# ─────────────────────────────────────────────
# 4. MLP 순방향 (resimulation)
# ─────────────────────────────────────────────
def load_mlp_forward(n_t):
    try:
        import tensorflow as tf
        import keras
        from keras import layers
    except Exception:
        print("  [경고] tensorflow 없음 → resimulation 비활성화")
        return None
    HID = [128, 256, 256, 128]; L2 = 1e-5
    def build():
        inp = keras.Input(shape=(N_PARAMS,)); x = inp
        for h in HID:
            x = layers.Dense(h, kernel_regularizer=keras.regularizers.l2(L2))(x)
            x = layers.Activation(tf.nn.silu)(x)
        return keras.Model(inp, layers.Dense(n_t * 4, activation="linear")(x))
    if (MLP_SINGLE_DIR / "scalers.npz").exists() and \
       (MLP_SINGLE_DIR / "checkpoints" / "model.keras").exists():
        sc = np.load(MLP_SINGLE_DIR / "scalers.npz")
        model = keras.models.load_model(
            MLP_SINGLE_DIR / "checkpoints" / "model.keras",
            compile=False, custom_objects={"silu": tf.nn.silu, "swish": tf.nn.silu})
        print("  resimulation: outputs_single 사용")
    else:
        fold1 = MLP_KFOLD_DIR / "fold1"
        if not (fold1 / "scalers.npz").exists():
            print("  [경고] MLP 산출물 없음 → resimulation 비활성화")
            return None
        sc = np.load(fold1 / "scalers.npz")
        model = build(); model.load_weights(str(fold1 / "model.weights.h5"))
        print("  resimulation: outputs_kfold/fold1 사용")
    p_mean, p_std = sc["param_mean"], sc["param_std"]
    log_mask = sc["param_log_mask"].astype(bool)
    o_mean, o_std = sc["out_mean"], sc["out_std"]
    def predict_fn(params_phys):
        Xt = params_phys.copy().astype(np.float64)
        Xt[:, log_mask] = np.log10(np.clip(Xt[:, log_mask], 1e-300, None))
        Xn = ((Xt - p_mean) / p_std).astype(np.float32)
        return model(Xn, training=False).numpy().reshape(-1, n_t, 4) * o_std + o_mean
    return predict_fn


# ─────────────────────────────────────────────
# 5. 물리 규칙 검증
# ─────────────────────────────────────────────
def physics_ok(curves):
    """
    curves: (N,42,4) → 각 후보가 물리규칙 만족하는지 (N,) bool
    규칙: lymph/vessel/decay 단조증가, ecm 단조감소, 총합≈100%
    """
    lym, ves, dec, ecm = [curves[..., k] for k in range(4)]
    inc_ok = (np.diff(lym, axis=1).min(1) > -MONO_TOL) & \
             (np.diff(ves, axis=1).min(1) > -MONO_TOL) & \
             (np.diff(dec, axis=1).min(1) > -MONO_TOL)
    dec_ok = np.diff(ecm, axis=1).max(1) < MONO_TOL
    total = curves.sum(axis=2)  # (N,42)
    mass_ok = np.abs(total - 100.0).max(1) < MASS_TOL
    return inc_ok & dec_ok & mass_ok


# ─────────────────────────────────────────────
# 6. 역추정 + 검증
# ─────────────────────────────────────────────
def inverse_predict(model, cond_vec, n_samples=N_SAMPLES):
    model.eval()
    with torch.no_grad():
        c = torch.tensor(cond_vec, dtype=torch.float32).unsqueeze(0).repeat(n_samples, 1)
        z = torch.randn(n_samples, N_PARAMS)
        x, _ = model(z, c, rev=True)
    return x.numpy()


def resim_filter(cand_phys, target_final, predict_fn):
    """후보 → 순방향 곡선 → (최종값 일치 + 물리규칙) 채택."""
    curves = predict_fn(cand_phys)                      # (N,42,4)
    pred_final = curves[:, -1, :]
    final_mae = np.abs(pred_final - target_final[None]).mean(1)
    phys = physics_ok(curves)
    # 물리규칙 통과 + 최종값 임계 이내, 부족하면 상위비율
    base = phys & (final_mae <= RESIM_TOL)
    n_keep = max(int(len(final_mae) * RESIM_KEEP_FRAC), int(base.sum()))
    valid = np.where(phys)[0]
    if len(valid) == 0:
        return base, final_mae
    order = valid[np.argsort(final_mae[valid])]
    keep = np.zeros(len(cand_phys), dtype=bool)
    keep[order[:n_keep]] = True
    return keep, final_mae


def summarize(cand_norm, keep=None):
    X = cand_norm[keep] if keep is not None and keep.sum() > 0 else cand_norm
    out = {}
    for j, name in enumerate(PARAM_NAMES):
        v = X[:, j]
        out[name] = {"median": float(np.median(v)),
                     "p05": float(np.percentile(v, 5)),
                     "p95": float(np.percentile(v, 95)),
                     "identifiability": IDENTIFIABILITY[name]}
    return out


# ─────────────────────────────────────────────
# 7. 학습
# ─────────────────────────────────────────────
def train_cinn(model, Xtr, Ctr, Xva, Cva):
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=30)
    Xtr_t, Ctr_t = torch.tensor(Xtr), torch.tensor(Ctr)
    Xva_t, Cva_t = torch.tensor(Xva), torch.tensor(Cva)
    best = np.inf; best_state = None; pat = 0; n = len(Xtr)
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(n)
        for i in range(0, n, BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            z, ld = model(Xtr_t[b], Ctr_t[b])
            loss = nll_loss(z, ld)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        model.eval()
        with torch.no_grad():
            zv, ldv = model(Xva_t, Cva_t); vl = nll_loss(zv, ldv).item()
        sched.step(vl)
        if vl < best - 1e-4:
            best = vl; best_state = {k: v.clone() for k, v in model.state_dict().items()}; pat = 0
        else:
            pat += 1
        if ep % 50 == 0 or ep == EPOCHS - 1:
            print(f"  ep{ep:3d}: val_nll={vl:.3f}  best={best:.3f}")
        if pat >= PATIENCE:
            print(f"  조기종료 ep{ep}"); break
    if best_state: model.load_state_dict(best_state)
    return best


# ─────────────────────────────────────────────
# 8. 메인
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  cINN 역방향 (최종농도 4개 → 파라미터 분포)")
    print("=" * 60)
    set_seed()

    print("\n[1] 데이터 로드")
    P, C, ref_t, cases = load_data()
    n_t = len(ref_t)

    print("\n[2] 분할")
    rng = np.random.default_rng(SEED); idx = rng.permutation(len(cases))
    n_te = int(len(cases) * TEST_RATIO)
    ite, rest = idx[:n_te], idx[n_te:]
    n_va = int(len(rest) * 0.15); iva, itr = rest[:n_va], rest[n_va:]
    print(f"  train={len(itr)}, val={len(iva)}, test={len(ite)}")

    print("\n[3] 스케일링 (condition=최종농도 4개)")
    ps = ParamScaler().fit(P[itr])
    F = final_conc(C)
    cs = CondScaler().fit(F[itr])
    Xtr, Xva = ps.transform(P[itr]), ps.transform(P[iva])
    Ctr, Cva = cs.transform(F[itr]), cs.transform(F[iva])

    print("\n[4] cINN 학습")
    model = cINN()
    best = train_cinn(model, Xtr, Ctr, Xva, Cva)

    print("\n[5] MLP 순방향 로드")
    predict_fn = load_mlp_forward(n_t) if RESIM_VALIDATE else None

    print("\n[6] 테스트 역추정 + 검증")
    id_widths = {"high": [], "low": []}
    results = []
    for tc in range(min(10, len(ite))):
        gi = ite[tc]
        cond = cs.transform(F[gi:gi + 1])[0]
        cand_n = inverse_predict(model, cond)
        cand_p = ps.inverse(cand_n)
        if predict_fn is not None:
            keep, _ = resim_filter(cand_p, F[gi], predict_fn)
        else:
            keep = np.ones(len(cand_p), dtype=bool)
        summ = summarize(cand_n, keep)
        results.append({"case": int(cases[gi]), "n_kept": int(keep.sum()), "summary": summ})
        for name, s in summ.items():
            id_widths[IDENTIFIABILITY[name]].append(s["p95"] - s["p05"])

    print("\n  [식별성별 분포 폭] (정규화 5~95%)")
    for lv in ["high", "low"]:
        if id_widths[lv]:
            note = "좁아야 정상" if lv == "high" else "넓어야 정상"
            print(f"    {lv:5s}: {np.mean(id_widths[lv]):.2f}  ({note})")

    r0 = results[0]; gi0 = ite[0]; p_true = P[gi0]
    print(f"\n  [대표 케이스 {r0['case']}] 채택 {r0['n_kept']}/{N_SAMPLES}")
    print(f"  입력 최종농도: {final_conc(C[gi0:gi0+1])[0].round(2)}")
    print(f"  {'param':10s} {'식별성':>6s} {'중앙값':>10s} {'5~95% 범위':>20s}  실제")
    for j, name in enumerate(PARAM_NAMES):
        s = r0["summary"][name]
        def to_phys(val):
            z = np.zeros((1, 10)); z[0, j] = val
            return ps.inverse(z)[0, j]
        print(f"  {name:10s} {s['identifiability']:>6s} {to_phys(s['median']):10.2e} "
              f"[{to_phys(s['p05']):.1e}, {to_phys(s['p95']):.1e}]  {p_true[j]:.1e}")

    print("\n[7] 저장")
    torch.save(model.state_dict(), OUTPUT_DIR / "cinn_final.pt")
    np.savez(OUTPUT_DIR / "cinn_final_scalers.npz",
             param_mean=ps.mean_, param_std=ps.std_, param_log_mask=ps.log_mask,
             cond_mean=cs.mean_, cond_std=cs.std_, ref_t=ref_t)
    with open(OUTPUT_DIR / "cinn_final_results.json", "w", encoding="utf-8") as f:
        json.dump({"best_val_nll": best, "test_cases": results}, f,
                  indent=2, ensure_ascii=False)
    print(f"  저장: {OUTPUT_DIR}/")
    print("\n완료.")


if __name__ == "__main__":
    main()