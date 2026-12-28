from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union
import numpy as np
import torch


def quat_xyzw_to_mat_np(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, 1e-12)
    x, y, z, w = (q[..., 0], q[..., 1], q[..., 2], q[..., 3])
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[..., 0, 1] = 2.0 * (x * y - z * w)
    R[..., 0, 2] = 2.0 * (x * z + y * w)
    R[..., 1, 0] = 2.0 * (x * y + z * w)
    R[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[..., 1, 2] = 2.0 * (y * z - x * w)
    R[..., 2, 0] = 2.0 * (x * z - y * w)
    R[..., 2, 1] = 2.0 * (y * z + x * w)
    R[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def mat_to_quat_xyzw_np(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise ValueError("Expected finite 3x3 rotation matrix")
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(max(tr + 1.0, 1e-15))
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-15))
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] >= m[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-15))
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-15))
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def mat_to_rot6d_np(R: np.ndarray, dtype=None) -> np.ndarray:
    arr = np.asarray(R) if dtype is None else np.asarray(R, dtype=dtype)
    return np.concatenate([arr[..., :, 0], arr[..., :, 1]], axis=-1)


def quat_xyzw_to_rot6d_np(quat: np.ndarray) -> np.ndarray:
    return mat_to_rot6d_np(quat_xyzw_to_mat_np(quat), dtype=np.float32)


def so3_exp_np(omega: np.ndarray) -> np.ndarray:
    w = np.asarray(omega, dtype=np.float64)
    theta = np.linalg.norm(w, axis=-1)
    small = theta < 0.0001
    theta_safe = np.where(small, 1.0, theta)
    t2 = theta * theta
    A = np.where(small, 1.0 - t2 / 6.0 + t2 * t2 / 120.0, np.sin(theta_safe) / theta_safe)
    B = np.where(
        small, 0.5 - t2 / 24.0 + t2 * t2 / 720.0, (1.0 - np.cos(theta_safe)) / (theta_safe * theta_safe)
    )
    wx, wy, wz = (w[..., 0], w[..., 1], w[..., 2])
    K = np.zeros(w.shape[:-1] + (3, 3), dtype=np.float64)
    K[..., 0, 1] = -wz
    K[..., 0, 2] = wy
    K[..., 1, 0] = wz
    K[..., 1, 2] = -wx
    K[..., 2, 0] = -wy
    K[..., 2, 1] = wx
    K2 = np.einsum("...ij,...jk->...ik", K, K)
    I = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    return I + A[..., None, None] * K + B[..., None, None] * K2


def so3_log_np(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    orig_shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    N = R_flat.shape[0]
    v = 0.5 * np.stack(
        [
            R_flat[:, 2, 1] - R_flat[:, 1, 2],
            R_flat[:, 0, 2] - R_flat[:, 2, 0],
            R_flat[:, 1, 0] - R_flat[:, 0, 1],
        ],
        axis=-1,
    )
    s = np.linalg.norm(v, axis=-1)
    c = np.clip(0.5 * (R_flat[:, 0, 0] + R_flat[:, 1, 1] + R_flat[:, 2, 2] - 1.0), -1.0, 1.0)
    theta = np.arctan2(s, c)
    out = np.empty((N, 3), dtype=np.float64)
    small_mask = (s < 0.0001) & (c > 0.0)
    near_pi_mask = c <= -1.0 + 1e-06
    reg_mask = ~small_mask & ~near_pi_mask
    if np.any(small_mask):
        s_sm = s[small_mask]
        out[small_mask] = v[small_mask] * (1.0 + s_sm * s_sm / 6.0)[:, None]
    if np.any(reg_mask):
        out[reg_mask] = v[reg_mask] * (theta[reg_mask] / s[reg_mask])[:, None]
    if np.any(near_pi_mask):
        idxs = np.nonzero(near_pi_mask)[0]
        I3 = np.eye(3, dtype=np.float64)
        for idx in idxs:
            Ri = R_flat[idx]
            ci = c[idx]
            vi = v[idx]
            th = theta[idx]
            S = (Ri + Ri.T - 2.0 * ci * I3) / (2.0 * (1.0 - ci))
            diag = np.diag(S)
            best_col = int(np.argmax(diag))
            axis = S[:, best_col].copy()
            anorm = float(np.linalg.norm(axis))
            if anorm < 1e-12:
                axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                axis /= anorm
            if s[idx] > 1e-12:
                if float(np.dot(axis, vi)) < 0.0:
                    axis = -axis
            else:
                for k in range(3):
                    if abs(axis[k]) > 1e-08:
                        if axis[k] < 0.0:
                            axis = -axis
                        break
            out[idx] = th * axis
    return out.reshape(orig_shape + (3,))


def compute_left_action_delta_m(pos: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float64)
    dp = pos[1:] - pos[:-1]
    R = quat_xyzw_to_mat_np(quat_xyzw)
    dR = np.einsum("...ij,...kj->...ik", R[1:], R[:-1])
    dw = so3_log_np(dR)
    return np.concatenate([dp, dw], axis=-1).astype(np.float32)


def so3_log_torch(R: torch.Tensor) -> torch.Tensor:
    orig_shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    v = 0.5 * torch.stack(
        [Rf[:, 2, 1] - Rf[:, 1, 2], Rf[:, 0, 2] - Rf[:, 2, 0], Rf[:, 1, 0] - Rf[:, 0, 1]], dim=-1
    )
    v_sq = (v * v).sum(dim=-1)
    s = torch.sqrt(v_sq + 1e-24)
    c = (0.5 * (Rf[:, 0, 0] + Rf[:, 1, 1] + Rf[:, 2, 2] - 1.0)).clamp(-1.0, 1.0)
    theta = torch.atan2(s, c)
    small = (v_sq < 1e-08) & (c > 0.0)
    near_pi = c <= -1.0 + 1e-06
    scale_small = 1.0 + v_sq / 6.0
    scale_reg = theta / s.clamp(min=1e-12)
    out = v * torch.where(small, scale_small, scale_reg).unsqueeze(-1)
    if near_pi.any():
        I3 = torch.eye(3, device=Rf.device, dtype=Rf.dtype).unsqueeze(0)
        idxs = torch.nonzero(near_pi, as_tuple=False).squeeze(-1)
        R_pi = Rf[idxs]
        c_pi = c[idxs].view(-1, 1, 1)
        S = (R_pi + R_pi.transpose(-1, -2) - 2.0 * c_pi * I3) / (2.0 * (1.0 - c_pi)).clamp(min=1e-12)
        diag = torch.diagonal(S, dim1=-2, dim2=-1)
        best = torch.argmax(diag, dim=-1)
        axes = S[torch.arange(idxs.shape[0], device=Rf.device), :, best]
        axes = axes / axes.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        v_pi = v[idxs]
        s_pi = v_pi.norm(dim=-1)
        dot = (axes * v_pi).sum(dim=-1)
        flip = (s_pi > 1e-07) & (dot < 0.0)
        axes = torch.where(flip.unsqueeze(-1), -axes, axes)
        out = out.clone()
        out[idxs] = theta[idxs].unsqueeze(-1) * axes
    return out.reshape(orig_shape + (3,))


def _fit_huber_irls_1d(
    X: np.ndarray, y: np.ndarray, delta: float = 1.35, ridge: float = 0.0001, max_iter: int = 80
) -> Tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu_x = X.mean(axis=0)
    sd_x = np.maximum(X.std(axis=0), 1e-06)
    Xs = (X - mu_x) / sd_x
    X1 = np.concatenate([Xs, np.ones((Xs.shape[0], 1), dtype=np.float64)], axis=1)
    d = X1.shape[1]
    I_reg = np.eye(d, dtype=np.float64) * ridge
    I_reg[-1, -1] = 0.0
    w = np.linalg.solve(X1.T @ X1 + I_reg, X1.T @ y)
    for _ in range(max_iter):
        r = y - X1 @ w
        mad = float(np.median(np.abs(r - np.median(r)))) * 1.4826 + 1e-06
        u = np.abs(r) / (delta * mad)
        sw = 1.0 / np.maximum(u, 1.0)
        Xw = X1 * sw[:, None]
        w_new = np.linalg.solve(Xw.T @ X1 + I_reg, Xw.T @ y)
        if float(np.max(np.abs(w_new - w))) < 1e-07:
            w = w_new
            break
        w = w_new
    coef_orig = w[:-1] / sd_x
    intercept_orig = float(w[-1] - np.dot(coef_orig, mu_x))
    return (coef_orig, intercept_orig)


@dataclass
class NominalMapB1:
    A: np.ndarray
    b: np.ndarray
    fit_split_sha256: str = ""
    saturation_rate_fit: float = 0.0
    per_axis_nyq_dc_max: float = 1.0

    @classmethod
    def fit(cls, dm_fit: np.ndarray, u_fit: np.ndarray, split_sha256: str = "") -> "NominalMapB1":
        dm = np.asarray(dm_fit, dtype=np.float64)
        u = np.asarray(u_fit, dtype=np.float64)
        assert dm.ndim == 2 and dm.shape[1] == 6 and (u.shape == dm.shape)
        A = np.zeros((6, 6), dtype=np.float64)
        b = np.zeros(6, dtype=np.float64)
        for j in range(6):
            A[j], b[j] = _fit_huber_irls_1d(dm, u[:, j])
        pred = dm @ A.T + b[None, :]
        sat_rate = float(np.mean(np.max(np.abs(pred), axis=-1) > 1.0))
        return cls(
            A=A, b=b, fit_split_sha256=split_sha256, saturation_rate_fit=sat_rate, per_axis_nyq_dc_max=1.0
        )

    def predict_np(self, dm: np.ndarray) -> np.ndarray:
        dm_arr = np.asarray(dm, dtype=np.float64)
        return (dm_arr @ self.A.T + self.b).astype(np.float32)

    def predict_torch(self, dm: torch.Tensor) -> torch.Tensor:
        A_t = torch.as_tensor(self.A, device=dm.device, dtype=torch.float32)
        b_t = torch.as_tensor(self.b, device=dm.device, dtype=torch.float32)
        return torch.matmul(dm.float(), A_t.t()) + b_t

    def to_dict(self) -> dict:
        return {
            "A": self.A.tolist(),
            "b": self.b.tolist(),
            "fit_split_sha256": self.fit_split_sha256,
            "saturation_rate_fit": self.saturation_rate_fit,
            "per_axis_nyq_dc_max": self.per_axis_nyq_dc_max,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NominalMapB1":
        return cls(
            A=np.asarray(d["A"], dtype=np.float64),
            b=np.asarray(d["b"], dtype=np.float64),
            fit_split_sha256=str(d.get("fit_split_sha256", "")),
            saturation_rate_fit=float(d.get("saturation_rate_fit", 0.0)),
            per_axis_nyq_dc_max=float(d.get("per_axis_nyq_dc_max", 1.0)),
        )


@dataclass
class OfflineRegimeEM:
    A2: np.ndarray
    D2: np.ndarray
    b2: np.ndarray
    sigma0_diag: np.ndarray
    mu0: float
    mu1: float
    sigma_sq: float
    pi1: float
    sep: float
    degenerate: bool
    eps: float = 0.0001

    @classmethod
    def fit_offline_gt(
        cls,
        dm_t_fit: np.ndarray,
        dm_prev_fit: np.ndarray,
        u_fit: np.ndarray,
        eps: float = 0.0001,
        var_floor: float = 0.05,
        sep_thresh: float = 0.5,
        max_iter: int = 200,
    ) -> Tuple["OfflineRegimeEM", np.ndarray]:
        X = np.concatenate(
            [np.asarray(dm_t_fit, dtype=np.float64), np.asarray(dm_prev_fit, dtype=np.float64)], axis=-1
        )
        u = np.asarray(u_fit, dtype=np.float64)
        A2 = np.zeros((6, 6), dtype=np.float64)
        D2 = np.zeros((6, 6), dtype=np.float64)
        b2 = np.zeros(6, dtype=np.float64)
        for j in range(6):
            coef, intercept = _fit_huber_irls_1d(X, u[:, j])
            A2[j] = coef[:6]
            D2[j] = coef[6:]
            b2[j] = intercept
        R_em = u - (X[:, :6] @ A2.T + X[:, 6:] @ D2.T + b2[None, :])
        med = np.median(R_em, axis=0)
        mad = np.median(np.abs(R_em - med[None, :]), axis=0)
        sigma0 = 1.4826 * mad + eps
        d_val = np.linalg.norm(R_em / sigma0[None, :], axis=-1)
        y = np.log(d_val + eps)
        mu0 = float(np.percentile(y, 25))
        mu1 = float(np.percentile(y, 85))
        if mu1 <= mu0 + 0.001:
            mu1 = mu0 + 0.5
        sigma_sq = max(float(np.var(y)), var_floor)
        pi1 = 0.25
        for _ in range(max_iter):
            log_p0 = np.log(max(1.0 - pi1, 1e-06)) - 0.5 * (y - mu0) ** 2 / sigma_sq
            log_p1 = np.log(max(pi1, 1e-06)) - 0.5 * (y - mu1) ** 2 / sigma_sq
            logit = np.clip(log_p1 - log_p0, -40.0, 40.0)
            z = 1.0 / (1.0 + np.exp(-logit))
            w1 = float(np.sum(z)) + 1e-08
            w0 = float(np.sum(1.0 - z)) + 1e-08
            mu0_new = float(np.sum((1.0 - z) * y) / w0)
            mu1_new = float(np.sum(z * y) / w1)
            if mu0_new > mu1_new:
                mu0_new, mu1_new = (mu1_new, mu0_new)
                z = 1.0 - z
                w0, w1 = (w1, w0)
            var_new = float(np.sum((1.0 - z) * (y - mu0_new) ** 2 + z * (y - mu1_new) ** 2) / len(y))
            var_new = max(var_new, var_floor)
            pi1_new = float(np.clip(w1 / len(y), 0.02, 0.98))
            if (
                abs(mu0_new - mu0) < 1e-06
                and abs(mu1_new - mu1) < 1e-06
                and (abs(var_new - sigma_sq) < 1e-06)
            ):
                mu0, mu1, sigma_sq, pi1 = (mu0_new, mu1_new, var_new, pi1_new)
                break
            mu0, mu1, sigma_sq, pi1 = (mu0_new, mu1_new, var_new, pi1_new)
        sep = float((mu1 - mu0) / np.sqrt(sigma_sq))
        degenerate = not np.isfinite(sep) or sep <= sep_thresh
        model = cls(
            A2=A2,
            D2=D2,
            b2=b2,
            sigma0_diag=sigma0,
            mu0=mu0,
            mu1=mu1,
            sigma_sq=sigma_sq,
            pi1=pi1,
            sep=sep,
            degenerate=degenerate,
            eps=eps,
        )
        z_star = model.posterior_offline_gt(dm_t_fit, dm_prev_fit, u_fit)
        return (model, z_star)

    def posterior_offline_gt(self, dm_t: np.ndarray, dm_prev: np.ndarray, u: np.ndarray) -> np.ndarray:
        if self.degenerate:
            raise ValueError("Degenerate OfflineRegimeEM has no usable posterior")
        dm_t = np.asarray(dm_t, dtype=np.float64)
        dm_prev = np.asarray(dm_prev, dtype=np.float64)
        u = np.asarray(u, dtype=np.float64)
        R_em = u - (dm_t @ self.A2.T + dm_prev @ self.D2.T + self.b2[None, :])
        d_val = np.linalg.norm(R_em / self.sigma0_diag[None, :], axis=-1)
        y = np.log(d_val + self.eps)
        tau_star = 0.5 * (self.mu0 + self.mu1) + self.sigma_sq / max(self.mu1 - self.mu0, 1e-06) * np.log(
            (1.0 - self.pi1) / max(self.pi1, 1e-06)
        )
        slope = (self.mu1 - self.mu0) / self.sigma_sq
        logit = np.clip(slope * (y - tau_star), -40.0, 40.0)
        return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "A2": self.A2.tolist(),
            "D2": self.D2.tolist(),
            "b2": self.b2.tolist(),
            "sigma0_diag": self.sigma0_diag.tolist(),
            "mu0": self.mu0,
            "mu1": self.mu1,
            "sigma_sq": self.sigma_sq,
            "pi1": self.pi1,
            "sep": self.sep,
            "degenerate": self.degenerate,
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OfflineRegimeEM":
        return cls(
            A2=np.asarray(d["A2"], dtype=np.float64),
            D2=np.asarray(d["D2"], dtype=np.float64),
            b2=np.asarray(d["b2"], dtype=np.float64),
            sigma0_diag=np.asarray(d["sigma0_diag"], dtype=np.float64),
            mu0=float(d["mu0"]),
            mu1=float(d["mu1"]),
            sigma_sq=float(d["sigma_sq"]),
            pi1=float(d["pi1"]),
            sep=float(d["sep"]),
            degenerate=bool(d["degenerate"]),
            eps=float(d.get("eps", 0.0001)),
        )


@dataclass
class ZScoreNormalizer:
    mean: np.ndarray
    std: np.ndarray
    eps: float = 0.0001

    @classmethod
    def fit(cls, x: np.ndarray, eps: float = 0.0001) -> "ZScoreNormalizer":
        arr = np.asarray(x, dtype=np.float64)
        flat = arr.reshape(-1, arr.shape[-1])
        mean = flat.mean(axis=0).astype(np.float32)
        std = np.maximum(flat.std(axis=0), eps).astype(np.float32)
        return cls(mean=mean, std=std, eps=eps)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def unnormalize(self, x_norm: np.ndarray) -> np.ndarray:
        return (np.asarray(x_norm, dtype=np.float32) * self.std + self.mean).astype(np.float32)

    def normalize_torch(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.as_tensor(self.mean, device=x.device, dtype=torch.float32)
        s = torch.as_tensor(self.std, device=x.device, dtype=torch.float32)
        return (x.float() - m) / s

    def unnormalize_torch(self, x_norm: torch.Tensor) -> torch.Tensor:
        m = torch.as_tensor(self.mean, device=x_norm.device, dtype=torch.float32)
        s = torch.as_tensor(self.std, device=x_norm.device, dtype=torch.float32)
        return x_norm.float() * s + m

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "eps": self.eps}

    @classmethod
    def from_dict(cls, d: dict) -> "ZScoreNormalizer":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
            eps=float(d.get("eps", 0.0001)),
        )


@dataclass
class ResidualScale6D:
    sigma: np.ndarray
    eps: float = 0.001

    @classmethod
    def fit(cls, residuals: np.ndarray, eps: float = 0.001) -> "ResidualScale6D":
        arr = np.asarray(residuals, dtype=np.float64).reshape(-1, 6)
        rms = np.sqrt(np.mean(arr * arr, axis=0))
        sigma = np.maximum(rms, eps).astype(np.float32)
        return cls(sigma=sigma, eps=eps)

    def normalize(self, r: np.ndarray) -> np.ndarray:
        return (np.asarray(r, dtype=np.float32) / self.sigma).astype(np.float32)

    def unnormalize(self, r_std: np.ndarray) -> np.ndarray:
        return (np.asarray(r_std, dtype=np.float32) * self.sigma).astype(np.float32)

    def unnormalize_torch(self, r_std: torch.Tensor) -> torch.Tensor:
        s = torch.as_tensor(self.sigma, device=r_std.device, dtype=torch.float32)
        return r_std.float() * s

    def to_dict(self) -> dict:
        return {"type": "residual_scale_6d", "sigma": self.sigma.tolist(), "eps": self.eps}

    @classmethod
    def from_dict(cls, d: dict) -> "ResidualScale6D":
        return cls(sigma=np.asarray(d["sigma"], dtype=np.float32), eps=float(d.get("eps", 0.001)))


ROBOT_NAMES: Tuple[str, ...] = ("Panda", "Sawyer")
ROBOT_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(ROBOT_NAMES)}


def resolve_robot_id(robot_name: str, robot_names: Sequence[str] = ROBOT_NAMES) -> int:
    for idx, name in enumerate(robot_names):
        if name == robot_name:
            return idx
    raise KeyError(f"Unsupported robot '{robot_name}'. Known robots: {tuple(robot_names)}")


def encode_robot_onehot(robot_name: str, robot_names: Sequence[str] = ROBOT_NAMES) -> np.ndarray:
    rid = resolve_robot_id(robot_name, robot_names=robot_names)
    out = np.zeros((len(robot_names),), dtype=np.float32)
    out[rid] = 1.0
    return out


def weighted_quantile_nd(values: np.ndarray, weights: Optional[np.ndarray], q: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    squeeze_1d = arr.ndim == 1
    if squeeze_1d:
        arr = arr[:, None]
    assert arr.ndim == 2 and arr.shape[0] > 0, f"Expected non-empty 2D array, got {arr.shape}"
    qf = float(q)
    assert 0.0 <= qf <= 1.0, f"Quantile q must lie in [0, 1], got {qf}"
    if weights is None:
        res = np.quantile(arr, qf, axis=0)
        return res[0] if squeeze_1d else res
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    assert w.shape[0] == arr.shape[0], f"Weight length {w.shape[0]} != values length {arr.shape[0]}"
    assert np.all(np.isfinite(w)) and np.all(w >= 0.0) and (float(w.sum()) > 0.0), "Invalid sample weights!"
    keep = w > 0.0
    arr = arr[keep]
    w = w[keep]
    w = w / float(w.sum())
    D = arr.shape[1]
    out = np.empty((D,), dtype=np.float64)
    for d in range(D):
        col = arr[:, d]
        order = np.argsort(col, kind="mergesort")
        s_col = col[order]
        s_w = w[order]
        cdf = np.cumsum(s_w)
        idx = int(np.searchsorted(cdf, qf, side="left"))
        idx = min(max(idx, 0), len(s_col) - 1)
        out[d] = float(s_col[idx])
    return out[0] if squeeze_1d else out


@dataclass
class UnclippedQuantileNormalizer:
    q01: np.ndarray
    q99: np.ndarray
    eps: float = 0.0001

    @property
    def center(self) -> np.ndarray:
        return (0.5 * (self.q01.astype(np.float64) + self.q99.astype(np.float64))).astype(np.float32)

    @property
    def scale(self) -> np.ndarray:
        half_span = 0.5 * (self.q99.astype(np.float64) - self.q01.astype(np.float64))
        return np.maximum(half_span, float(self.eps)).astype(np.float32)

    @property
    def mean(self) -> np.ndarray:
        return self.center

    @property
    def std(self) -> np.ndarray:
        return self.scale

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        weights: Optional[np.ndarray] = None,
        q_lo: float = 0.01,
        q_hi: float = 0.99,
        eps: float = 0.0001,
    ) -> "UnclippedQuantileNormalizer":
        arr = np.asarray(x, dtype=np.float64)
        flat = arr.reshape(-1, arr.shape[-1])
        w_flat = None if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
        q01 = weighted_quantile_nd(flat, w_flat, q_lo).astype(np.float32)
        q99 = weighted_quantile_nd(flat, w_flat, q_hi).astype(np.float32)
        return cls(q01=q01, q99=q99, eps=float(eps))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float32) - self.center) / self.scale).astype(np.float32)

    def unnormalize(self, x_norm: np.ndarray) -> np.ndarray:
        return (np.asarray(x_norm, dtype=np.float32) * self.scale + self.center).astype(np.float32)

    def normalize_torch(self, x: torch.Tensor) -> torch.Tensor:
        c = torch.as_tensor(self.center, device=x.device, dtype=torch.float32)
        s = torch.as_tensor(self.scale, device=x.device, dtype=torch.float32)
        return (x.float() - c) / s

    def unnormalize_torch(self, x_norm: torch.Tensor) -> torch.Tensor:
        c = torch.as_tensor(self.center, device=x_norm.device, dtype=torch.float32)
        s = torch.as_tensor(self.scale, device=x_norm.device, dtype=torch.float32)
        return x_norm.float() * s + c

    def to_dict(self) -> dict:
        return {
            "type": "unclipped_q01_q99",
            "q01": self.q01.tolist(),
            "q99": self.q99.tolist(),
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "UnclippedQuantileNormalizer":
        return cls(
            q01=np.asarray(d["q01"], dtype=np.float32),
            q99=np.asarray(d["q99"], dtype=np.float32),
            eps=float(d.get("eps", 0.0001)),
        )


Normalizer1D = Union[ZScoreNormalizer, UnclippedQuantileNormalizer]


def normalizer_from_dict(d: dict) -> Normalizer1D:
    if d.get("type") == "unclipped_q01_q99" or ("q01" in d and "q99" in d):
        return UnclippedQuantileNormalizer.from_dict(d)
    return ZScoreNormalizer.from_dict(d)


@dataclass
class PerRobotResidualScale6D:
    sigma_by_robot: np.ndarray
    robot_names: Tuple[str, ...] = ROBOT_NAMES
    eps: float = 0.001

    @property
    def num_robots(self) -> int:
        return int(self.sigma_by_robot.shape[0])

    @classmethod
    def fit_weighted(
        cls,
        residuals: np.ndarray,
        robot_ids: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        robot_names: Sequence[str] = ROBOT_NAMES,
        eps: float = 0.001,
    ) -> "PerRobotResidualScale6D":
        arr = np.asarray(residuals, dtype=np.float64).reshape(-1, 6)
        rids = np.asarray(robot_ids, dtype=np.int64).reshape(-1)
        assert arr.shape[0] == rids.shape[0]
        if sample_weights is None:
            w_all = np.ones((arr.shape[0],), dtype=np.float64)
        else:
            w_all = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
            assert w_all.shape[0] == arr.shape[0]
        R = len(robot_names)
        sig = np.zeros((R, 6), dtype=np.float32)
        global_rms = np.maximum(
            np.sqrt(np.sum(w_all[:, None] * (arr * arr), axis=0) / max(float(w_all.sum()), 1e-12)), eps
        ).astype(np.float32)
        for r_idx in range(R):
            mask = (rids == r_idx) & (w_all > 0.0)
            if not np.any(mask):
                sig[r_idx] = global_rms
            else:
                wr = w_all[mask]
                rr = arr[mask]
                rms = np.sqrt(np.sum(wr[:, None] * (rr * rr), axis=0) / float(wr.sum()))
                sig[r_idx] = np.maximum(rms, eps).astype(np.float32)
        return cls(sigma_by_robot=sig, robot_names=tuple(robot_names), eps=float(eps))

    def sigma_for_robot_id(self, robot_id: int) -> np.ndarray:
        return self.sigma_by_robot[int(robot_id)]

    def sigma_for_robot_ids(self, robot_ids: np.ndarray) -> np.ndarray:
        return self.sigma_by_robot[np.asarray(robot_ids, dtype=np.int64)]

    def normalize_for_robot(self, r: np.ndarray, robot_ids: Union[int, np.ndarray]) -> np.ndarray:
        r_arr = np.asarray(r, dtype=np.float32)
        if isinstance(robot_ids, (int, np.integer)):
            return (r_arr / self.sigma_by_robot[int(robot_ids)]).astype(np.float32)
        s = self.sigma_by_robot[np.asarray(robot_ids, dtype=np.int64)]
        return (r_arr / s).astype(np.float32)

    def unnormalize_for_robot(self, r_std: np.ndarray, robot_ids: Union[int, np.ndarray]) -> np.ndarray:
        r_arr = np.asarray(r_std, dtype=np.float32)
        if isinstance(robot_ids, (int, np.integer)):
            return (r_arr * self.sigma_by_robot[int(robot_ids)]).astype(np.float32)
        s = self.sigma_by_robot[np.asarray(robot_ids, dtype=np.int64)]
        return (r_arr * s).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "type": "per_robot_residual_scale_6d",
            "robot_names": list(self.robot_names),
            "sigma_by_robot": self.sigma_by_robot.tolist(),
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PerRobotResidualScale6D":
        return cls(
            sigma_by_robot=np.asarray(d["sigma_by_robot"], dtype=np.float32),
            robot_names=tuple((str(x) for x in d.get("robot_names", ROBOT_NAMES))),
            eps=float(d.get("eps", 0.001)),
        )


ResidualScaleLike = Union[ResidualScale6D, PerRobotResidualScale6D]


def residual_scale_from_dict(d: dict) -> ResidualScaleLike:
    if d.get("type") == "per_robot_residual_scale_6d" or "sigma_by_robot" in d:
        return PerRobotResidualScale6D.from_dict(d)
    return ResidualScale6D.from_dict(d)


@dataclass
class StateEncoderSpec:
    schema_version: int
    state_dim: int
    robot_names: Tuple[str, ...]
    include_robot_id: bool = True
    legacy_state11_norm: Optional[Normalizer1D] = None
    legacy_grip2_norm: Optional[Normalizer1D] = None
    eef_pos_norm: Optional[Normalizer1D] = None
    grip_norm_by_robot: Optional[Dict[str, Normalizer1D]] = None

    def encode_state(self, state_11d: np.ndarray, robot_name: str) -> np.ndarray:
        s11 = np.asarray(state_11d, dtype=np.float32)
        if self.schema_version < 61:
            assert self.legacy_state11_norm is not None
            return self.legacy_state11_norm.normalize(s11)
        assert self.eef_pos_norm is not None and self.grip_norm_by_robot is not None
        assert (
            robot_name in self.grip_norm_by_robot
        ), f"Missing per-robot grip normalizer for '{robot_name}'! Available: {sorted(self.grip_norm_by_robot.keys())}"
        pos_n = self.eef_pos_norm.normalize(s11[..., :3])
        rot6d_raw = s11[..., 3:9].astype(np.float32)
        grip_n = self.grip_norm_by_robot[robot_name].normalize(s11[..., 9:11])
        if not self.include_robot_id:
            return np.concatenate([pos_n, rot6d_raw, grip_n], axis=-1).astype(np.float32)
        rob_oh = encode_robot_onehot(robot_name, robot_names=self.robot_names)
        if s11.ndim > 1:
            rob_oh = np.broadcast_to(rob_oh, s11.shape[:-1] + (len(self.robot_names),)).copy()
        return np.concatenate([pos_n, rot6d_raw, grip_n, rob_oh], axis=-1).astype(np.float32)

    def normalize_grip(self, grip_2d: np.ndarray, robot_name: str) -> np.ndarray:
        g2 = np.asarray(grip_2d, dtype=np.float32)
        if self.schema_version < 61:
            assert self.legacy_grip2_norm is not None
            return self.legacy_grip2_norm.normalize(g2)
        assert self.grip_norm_by_robot is not None and robot_name in self.grip_norm_by_robot
        return self.grip_norm_by_robot[robot_name].normalize(g2)


def resolve_stats_bundle(stats: dict, expected_manifest_sha256: Optional[str] = None, *, prebuilt=False) -> dict:
    sv = int(stats.get("schema_version", 1))
    computed_norm_sha = stats.get("normalizer_sha256") if prebuilt and sv >= 61 else None
    if not computed_norm_sha:
        computed_norm_sha = compute_normalizer_sha256(stats)
    if sv >= 61:
        declared_norm_sha = str(stats.get("normalizer_sha256", ""))
        if declared_norm_sha != computed_norm_sha:
            raise RuntimeError(
                f"stats normalizer_sha256 mismatch! declared={declared_norm_sha[:12]} vs computed={computed_norm_sha[:12]}"
            )
        if expected_manifest_sha256 is not None:
            declared_msha = str(stats.get("manifest_sha256", ""))
            if declared_msha != str(expected_manifest_sha256):
                raise RuntimeError(
                    f"stats manifest_sha256 mismatch! stats={declared_msha[:12]} vs pack={str(expected_manifest_sha256)[:12]}"
                )
    u_norm = normalizer_from_dict(stats["u6_norm"] if "u6_norm" in stats else stats["u6_zscore"])
    dm_norm = normalizer_from_dict(stats["dm6_norm"] if "dm6_norm" in stats else stats["dm6_zscore"])
    robot_names = tuple((str(x) for x in stats.get("robot_names", ROBOT_NAMES)))
    inc_rob = bool(stats.get("include_robot_id", True)) if sv >= 61 else False
    if sv >= 61:
        eef_pos_norm = normalizer_from_dict(stats["eef_pos_norm"])
        grip_by_robot = {str(r): normalizer_from_dict(d) for r, d in stats["grip_norm_by_robot"].items()}
        expected_sdim = 11 + (len(robot_names) if inc_rob else 0)
        state_dim = int(stats.get("state_dim", expected_sdim))
        if state_dim != expected_sdim:
            raise RuntimeError(
                f"state_dim={state_dim} mismatch with expected {expected_sdim} (include_robot_id={inc_rob}, robots={robot_names})"
            )
        state_encoder = StateEncoderSpec(
            schema_version=sv,
            state_dim=state_dim,
            robot_names=robot_names,
            include_robot_id=inc_rob,
            eef_pos_norm=eef_pos_norm,
            grip_norm_by_robot=grip_by_robot,
        )
    else:
        state_encoder = StateEncoderSpec(
            schema_version=sv,
            state_dim=11,
            robot_names=robot_names,
            include_robot_id=False,
            legacy_state11_norm=normalizer_from_dict(stats["state11_zscore"]),
            legacy_grip2_norm=normalizer_from_dict(stats["grip2_zscore"]),
        )
    return {
        "schema_version": sv,
        "state_dim": state_encoder.state_dim,
        "include_robot_id": inc_rob,
        "robot_names": robot_names,
        "u_norm": u_norm,
        "dm_norm": dm_norm,
        "state_encoder": state_encoder,
        "normalizer_sha256": computed_norm_sha,
    }


def compute_normalizer_sha256(stats: dict) -> str:
    keys = (
        "schema_version",
        "state_dim",
        "include_robot_id",
        "robot_names",
        "rot6d_raw",
        "u6_zscore",
        "dm6_zscore",
        "state11_zscore",
        "grip2_zscore",
        "u6_norm",
        "dm6_norm",
        "eef_pos_norm",
        "grip_norm_by_robot",
        "b1",
        "b1_by_robot",
    )
    payload = {k: stats[k] for k in keys if k in stats}
    return compute_split_sha256(payload)


def compute_split_sha256(meta_obj: dict) -> str:
    payload = json.dumps(meta_obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def transform_world_eef_to_base_local(eef_pos, eef_quat, base_pos, base_quat):
    p, q, b, r = (np.asarray(x, dtype=np.float64) for x in (eef_pos, eef_quat, base_pos, base_quat))
    if any(x.shape[-1:] != (n,) or not np.isfinite(x).all() for x, n in zip((p, q, b, r), (3, 4, 3, 4))):
        raise ValueError("Expected finite positions and xyzw quaternions")
    r_norm = np.linalg.norm(r, axis=-1, keepdims=True)
    q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(r_norm < 1e-12) or np.any(q_norm < 1e-12):
        raise ValueError("Invalid zero quaternion")
    if np.all(b == 0) and np.all(r == [0, 0, 0, 1]):
        return p.copy(), q.copy()
    r = r / r_norm
    q = q / q_norm
    local = np.einsum("...ji,...j->...i", quat_xyzw_to_mat_np(r), p - b)
    a, c = -r[..., :3], q[..., :3]
    v = r[..., 3:] * c + q[..., 3:] * a + np.cross(a, c)
    w = r[..., 3:] * q[..., 3:] - (a * c).sum(axis=-1, keepdims=True)
    return local, np.concatenate((v, w), axis=-1)


def fit_b1_clean(dm, dm_prev, commands, episode_ids, split_sha256=""):
    dm, dm_prev, commands = (np.asarray(x, dtype=np.float64) for x in (dm, dm_prev, commands))
    ids = np.asarray(episode_ids)
    if ids.ndim != 1 or any(
        x.shape != (len(ids), 6) or not np.isfinite(x).all() for x in (dm, dm_prev, commands)
    ):
        raise ValueError("Invalid nominal fit data")
    episodes, indices = np.unique(ids, return_inverse=True)
    if len(episodes) < 5:
        raise ValueError("At least five distinct fit episodes are required")

    def estimate(mask):
        x, u = dm[mask], commands[mask]
        em, z = OfflineRegimeEM.fit_offline_gt(x, dm_prev[mask], u)
        if em.degenerate:
            raise ValueError("Degenerate OfflineRegimeEM")
        nominal = (z < 0.20) & (np.abs(u).max(axis=1) < 0.95)
        count = int(nominal.sum())
        if count < 500:
            raise ValueError(f"Insufficient nominal frames: {count} < 500")
        design = x[nominal]
        scaled = (design - design.mean(axis=0)) / np.maximum(design.std(axis=0), 1e-6)
        affine = np.column_stack((scaled, np.ones(count)))
        rank = int(np.linalg.matrix_rank(affine))
        cond = float(np.linalg.cond(affine))
        if rank != 7 or not cond < 1e3:
            raise ValueError(f"Invalid nominal design: rank={rank} cond={cond}")
        model = NominalMapB1.fit(design, u[nominal], split_sha256=split_sha256)
        return model, em, z, {"n_nom": count, "rank": rank, "cond": cond}

    b1, em, z_star, diagnostics = estimate(np.ones(len(ids), dtype=bool))
    diagnostics["folds"] = []
    for fold in range(5):
        held = indices % 5 == fold
        fitted, _, _, stats = estimate(~held)
        err = fitted.predict_np(dm[held]) - commands[held]
        stats.update(
            fold=fold,
            held_episodes=episodes[fold::5].tolist(),
            frames=int(held.sum()),
            rmse=np.sqrt(np.mean(err**2, axis=0)).tolist(),
        )
        diagnostics["folds"].append(stats)
    return b1, em, z_star, diagnostics
