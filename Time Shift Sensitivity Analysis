from sklearn.model_selection import KFold, LeaveOneOut, train_test_split
import argparse
import csv
import os
import glob
import time
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# ================= 基础设置 =================
SEED = 929  # 42, 2024

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

# ================= 实验模式开关 =================
# EXPERIMENT_MODE = "LOSO"           → 跨被试留一法（Leave-One-Subject-Out）
# EXPERIMENT_MODE = "within_subject" → 个体内十折交叉验证
EXPERIMENT_MODE = "within_subject"
TEMPORAL_SHIFTS_SEC = (-4, -2, 0, 2, 4, 6)


# ================= 通用工具 =================
def compute_metrics(y_true_idx, y_pred_idx):
    return {
        "class_acc": accuracy_score(y_true_idx, y_pred_idx),
        "class_f1": f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0),
        "class_precision": precision_score(y_true_idx, y_pred_idx, average="macro", zero_division=0),
        "class_recall": recall_score(y_true_idx, y_pred_idx, average="macro", zero_division=0),
    }

def ensure_label_shape(label, n_trials):
    label = np.asarray(label)
    if label.ndim == 2:
        if label.shape[0] == n_trials and label.shape[1] == 2:
            label = np.argmax(label, axis=1)
        elif label.shape[1] == n_trials and label.shape[0] == 2:
            label = np.argmax(label, axis=0)
        else:
            if label.shape[0] == n_trials:
                label = np.argmax(label, axis=1)
            elif label.shape[1] == n_trials:
                label = np.argmax(label, axis=0)
            else:
                raise ValueError(f"Unsupported label shape: {label.shape}, n_trials={n_trials}")
    elif label.ndim == 1:
        if label.shape[0] != n_trials:
            raise ValueError(f"Label length mismatch: {label.shape[0]} vs n_trials={n_trials}")
    else:
        raise ValueError(f"Unsupported label ndim: {label.ndim}")
    return label.astype(np.int64)


# ================= 数据预处理 =================
def sliding_windows_dual(eeg_5bands, hbo, hbr, eeg_fs=200, fnirs_fs=10, win_sec=10, step_sec=0.5, max_windows=5):
    eeg_5bands = np.asarray(eeg_5bands, dtype=np.float32)
    hbo = np.asarray(hbo, dtype=np.float32)
    hbr = np.asarray(hbr, dtype=np.float32)

    N, B, Ce, Te = eeg_5bands.shape
    _, Cf, Tf = hbo.shape

    eeg_win = int(round(win_sec * eeg_fs))
    eeg_step = int(round(step_sec * eeg_fs))
    fnirs_win = int(round(win_sec * fnirs_fs))
    fnirs_step = int(round(step_sec * fnirs_fs))

    n_wins_eeg = (Te - eeg_win) // eeg_step + 1 if Te >= eeg_win else 0
    n_wins_fnirs = (Tf - fnirs_win) // fnirs_step + 1 if Tf >= fnirs_win else 0
    n_wins = min(n_wins_eeg, n_wins_fnirs)
    if max_windows is not None:
        n_wins = min(n_wins, int(max_windows))

    if n_wins <= 0:
        ew = np.empty((N, 0, B, Ce, eeg_win), dtype=np.float32)
        ow = np.empty((N, 0, Cf, fnirs_win), dtype=np.float32)
        rw = np.empty((N, 0, Cf, fnirs_win), dtype=np.float32)
        return ew, ow, rw, 0

    e_list, o_list, r_list = [], [], []
    for i in range(n_wins):
        e_s, e_e = i * eeg_step, i * eeg_step + eeg_win
        f_s, f_e = i * fnirs_step, i * fnirs_step + fnirs_win
        e_list.append(eeg_5bands[:, :, :, e_s:e_e])
        o_list.append(hbo[:, :, f_s:f_e])
        r_list.append(hbr[:, :, f_s:f_e])

    ew = np.stack(e_list, axis=1)
    ow = np.stack(o_list, axis=1)
    rw = np.stack(r_list, axis=1)
    return ew, ow, rw, n_wins


class MAFINetDataset(Dataset):
    def __init__(self, eeg_5b, hbo, hbr, labels, target_eeg_channels=30):
        eeg_5b = np.asarray(eeg_5b, dtype=np.float32)
        hbo = np.asarray(hbo, dtype=np.float32)
        hbr = np.asarray(hbr, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)

        theta_raw = eeg_5b[:, 1, :, :]
        alpha_raw = eeg_5b[:, 2, :, :]
        beta_raw = eeg_5b[:, 3, :, :]

        current_c = theta_raw.shape[1]
        target_c = target_eeg_channels

        if current_c < target_c:
            pad_size = target_c - current_c
            theta_padded = np.pad(theta_raw, ((0, 0), (0, pad_size), (0, 0)), mode='constant', constant_values=0)
            alpha_padded = np.pad(alpha_raw, ((0, 0), (0, pad_size), (0, 0)), mode='constant', constant_values=0)
            beta_padded = np.pad(beta_raw, ((0, 0), (0, pad_size), (0, 0)), mode='constant', constant_values=0)
        elif current_c > target_c:
            theta_padded = theta_raw[:, :target_c, :]
            alpha_padded = alpha_raw[:, :target_c, :]
            beta_padded = beta_raw[:, :target_c, :]
        else:
            theta_padded = theta_raw
            alpha_padded = alpha_raw
            beta_padded = beta_raw

        self.eeg_theta = torch.from_numpy(theta_padded).float()
        self.eeg_alpha = torch.from_numpy(alpha_padded).float()
        self.eeg_beta = torch.from_numpy(beta_padded).float()
        self.hbo = torch.from_numpy(hbo).float()
        self.hbr = torch.from_numpy(hbr).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "theta": self.eeg_theta[idx],
            "alpha": self.eeg_alpha[idx],
            "beta": self.eeg_beta[idx],
            "hbo": self.hbo[idx],
            "hbr": self.hbr[idx],
            "label": self.labels[idx],
        }


# ================= 测试阶段时间偏移敏感性分析 =================
def shift_fnirs_window(signal, shift_samples):
    """沿时间轴平移每个窗口，用窗口端点值补齐。"""
    if abs(shift_samples) >= signal.shape[-1]:
        raise ValueError("The fNIRS shift must be shorter than the test window.")
    if shift_samples > 0:
        return F.pad(signal[..., :-shift_samples], (shift_samples, 0), mode="replicate")
    if shift_samples < 0:
        advance = -shift_samples
        return F.pad(signal[..., advance:], (0, advance), mode="replicate")
    return signal


@torch.no_grad()
def evaluate_temporal_lag(model, test_dataset, shifts_sec=TEMPORAL_SHIFTS_SEC,
                          fnirs_fs=10, batch_size=16):
    """在测试窗口中同步平移 HbO、HbR，正值表示延后 fNIRS。"""
    if len(test_dataset) == 0 or fnirs_fs <= 0 or batch_size < 1:
        raise ValueError("Expected test windows, a positive sampling rate, and a positive batch size.")

    model.eval()
    model_device = next(model.parameters()).device
    batches = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    lag_results = {}

    for shift_sec in shifts_sec:
        shift_samples = int(round(shift_sec * fnirs_fs))
        correct = 0
        for batch in batches:
            hbo = shift_fnirs_window(batch["hbo"], shift_samples).to(model_device)
            hbr = shift_fnirs_window(batch["hbr"], shift_samples).to(model_device)
            outputs = model(
                batch["theta"].to(model_device),
                batch["alpha"].to(model_device),
                batch["beta"].to(model_device),
                hbo,
                hbr,
            )
            predictions = outputs["logits_hy"].argmax(dim=1).cpu()
            correct += (predictions == batch["label"]).sum().item()

        lag_results[f"lag_{shift_sec:+d}s_acc"] = correct / len(test_dataset)

    return lag_results


# ================= 基础网络组件 =================
class CBR(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, stride, padding):
        super().__init__()
        self.op = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.op(x)

# ================= 跨模态主干 (DPSM_CNN) =================
class MultiScaleDilatedCBR(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        mid_c = c_out // 2
        self.branch1 = nn.Sequential(
            nn.Conv1d(c_in, mid_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(mid_c),
            nn.ReLU(inplace=True)
        )
        self.branch2 = nn.Sequential(
            nn.Conv1d(c_in, mid_c, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm1d(mid_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        return torch.cat([x1, x2], dim=1)

class DPSM_CNN(nn.Module):
    def __init__(self, in_c):
        super().__init__()
        hidden_channels = max(1, in_c // 4)

        self.max_attention = nn.Sequential(
            nn.AdaptiveMaxPool1d(1),
            nn.Conv1d(in_c, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_channels, in_c, kernel_size=1),
        )
        self.avg_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_c, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_channels, in_c, kernel_size=1),
        )

        self.layer1 = CBR(in_c, in_c * 2, kernel_size=7, stride=2, padding=3)

        self.layer2_ms = MultiScaleDilatedCBR(in_c * 2, in_c * 4)
        self.avgpool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # Add the pooling-path outputs before sigmoid and channel modulation.
        attention = torch.sigmoid(self.max_attention(x) + self.avg_attention(x))
        x = x * attention
        x = self.layer1(x)
        x = self.layer2_ms(x)

        # Figure 2: Adaptive Avg Pooling and Flatten.
        return self.avgpool(x).flatten(1)


# ================= ACFF =================
class ACFF(nn.Module):
    def __init__(self, dim_ef, dim_ff, d_model=128, n_heads=4):
        super().__init__()
        self.proj_ef = nn.Linear(dim_ef, d_model)
        self.proj_ff = nn.Linear(dim_ff, d_model)
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
        self.layer_norm = nn.LayerNorm(d_model)
        self.score_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(inplace=True),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, f_to, f_ao, f_bo, f_tr, f_ar, f_br, f_or):
        t_to = self.proj_ef(f_to).unsqueeze(1)
        t_ao = self.proj_ef(f_ao).unsqueeze(1)
        t_bo = self.proj_ef(f_bo).unsqueeze(1)
        t_tr = self.proj_ef(f_tr).unsqueeze(1)
        t_ar = self.proj_ef(f_ar).unsqueeze(1)
        t_br = self.proj_ef(f_br).unsqueeze(1)
        t_or = self.proj_ff(f_or).unsqueeze(1)

        tokens = torch.cat([t_to, t_ao, t_bo, t_tr, t_ar, t_br, t_or], dim=1)
        attn_out, _ = self.self_attn(tokens, tokens, tokens)
        tokens = self.layer_norm(tokens + attn_out)
        scores = self.score_proj(tokens).squeeze(-1)
        fusion_weights = torch.sigmoid(scores)
        return fusion_weights


# ================= MAFINet =================
class MAFINet(nn.Module):
    def __init__(self, e_ch=30, f_ch=36, num_classes=2):
        super().__init__()
        self.e_ch = e_ch
        self.f_ch = f_ch

        self.dpsm_theta_o = DPSM_CNN(e_ch + f_ch)
        self.dpsm_alpha_o = DPSM_CNN(e_ch + f_ch)
        self.dpsm_beta_o  = DPSM_CNN(e_ch + f_ch)
        self.dpsm_theta_r = DPSM_CNN(e_ch + f_ch)
        self.dpsm_alpha_r = DPSM_CNN(e_ch + f_ch)
        self.dpsm_beta_r  = DPSM_CNN(e_ch + f_ch)
        self.dpsm_or      = DPSM_CNN(f_ch + f_ch)

        dim_c_ef = (e_ch + f_ch) * 4
        dim_c_ff = (f_ch + f_ch) * 4

        self.feature_fusion = ACFF(dim_ef=dim_c_ef, dim_ff=dim_c_ff, d_model=128, n_heads=4)

        self.head_theta_o = nn.Linear(dim_c_ef, num_classes)
        self.head_alpha_o = nn.Linear(dim_c_ef, num_classes)
        self.head_beta_o  = nn.Linear(dim_c_ef, num_classes)
        self.head_theta_r = nn.Linear(dim_c_ef, num_classes)
        self.head_alpha_r = nn.Linear(dim_c_ef, num_classes)
        self.head_beta_r  = nn.Linear(dim_c_ef, num_classes)
        self.head_or      = nn.Linear(dim_c_ff, num_classes)

        self.total_dim = dim_c_ef * 6 + dim_c_ff
        self.head_hy = nn.Sequential(nn.LayerNorm(self.total_dim), nn.Linear(self.total_dim, num_classes))
        self.loss_weights = nn.Parameter(torch.zeros(7))

    def forward(self, theta, alpha, beta, hbo, hbr):
        hbo_int = F.interpolate(hbo, size=theta.size(-1), mode="linear", align_corners=True)
        hbr_int = F.interpolate(hbr, size=theta.size(-1), mode="linear", align_corners=True)

        f_to = self.dpsm_theta_o(torch.cat([theta, hbo_int], 1))
        f_ao = self.dpsm_alpha_o(torch.cat([alpha, hbo_int], 1))
        f_bo = self.dpsm_beta_o(torch.cat([beta, hbo_int], 1))
        f_tr = self.dpsm_theta_r(torch.cat([theta, hbr_int], 1))
        f_ar = self.dpsm_alpha_r(torch.cat([alpha, hbr_int], 1))
        f_br = self.dpsm_beta_r(torch.cat([beta, hbr_int], 1))
        f_or = self.dpsm_or(torch.cat([hbo_int, hbr_int], 1))

        fusion_weights = self.feature_fusion(f_to, f_ao, f_bo, f_tr, f_ar, f_br, f_or)
        f_to_w = f_to * (0.5 + fusion_weights[:, 0:1])
        f_ao_w = f_ao * (0.5 + fusion_weights[:, 1:2])
        f_bo_w = f_bo * (0.5 + fusion_weights[:, 2:3])
        f_tr_w = f_tr * (0.5 + fusion_weights[:, 3:4])
        f_ar_w = f_ar * (0.5 + fusion_weights[:, 4:5])
        f_br_w = f_br * (0.5 + fusion_weights[:, 5:6])
        f_or_w = f_or * (0.5 + fusion_weights[:, 6:7])
        f_all = torch.cat([f_to_w, f_ao_w, f_bo_w, f_tr_w, f_ar_w, f_br_w, f_or_w], dim=1)

        out_dict = {
            "logits_hy": self.head_hy(f_all),
            "l_to": self.head_theta_o(f_to),
            "l_ao": self.head_alpha_o(f_ao),
            "l_bo": self.head_beta_o(f_bo),
            "l_tr": self.head_theta_r(f_tr),
            "l_ar": self.head_alpha_r(f_ar),
            "l_br": self.head_beta_r(f_br),
            "l_or": self.head_or(f_or),
        }
        out_dict["fusion_weights"] = fusion_weights
        return out_dict


# ================= Dynamic multi-branch deep supervision =================
def compute_mafinet_loss(outputs, labels, loss_params, entropy_lambda=0.01):
    keys_aux = ["l_to", "l_ao", "l_bo", "l_tr", "l_ar", "l_br", "l_or"]
    total_loss = F.cross_entropy(outputs["logits_hy"], labels)

    dynamic_weights_aux = 0.0 + 0.5 * torch.sigmoid(loss_params)
    for i, k in enumerate(keys_aux):
        total_loss += dynamic_weights_aux[i] * F.cross_entropy(outputs[k], labels)

    fusion_weights = outputs["fusion_weights"]
    p = fusion_weights / (fusion_weights.sum(dim=-1, keepdim=True) + 1e-8)
    entropy = -(p * torch.log(p + 1e-8)).sum(dim=-1)
    total_loss += entropy_lambda * entropy.mean()

    return total_loss


# ================= Trainer =================
class Trainer:
    def __init__(self, model, lr=1e-3, weight_decay=1e-4, device=device):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-6
        )

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0
        y_true_all, y_pred_all = [], []

        for batch in dataloader:
            theta = batch["theta"].to(self.device, non_blocking=True)
            alpha = batch["alpha"].to(self.device, non_blocking=True)
            beta  = batch["beta"].to(self.device, non_blocking=True)
            hbo   = batch["hbo"].to(self.device, non_blocking=True)
            hbr   = batch["hbr"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(theta, alpha, beta, hbo, hbr)

            loss = compute_mafinet_loss(outputs, labels, self.model.loss_weights)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            bs = labels.size(0)
            total_loss += loss.item() * bs

            pred = torch.argmax(outputs["logits_hy"], dim=1)
            y_true_all.extend(labels.detach().cpu().numpy().tolist())
            y_pred_all.extend(pred.detach().cpu().numpy().tolist())

        n = len(dataloader.dataset)
        metrics = compute_metrics(np.array(y_true_all), np.array(y_pred_all))
        metrics["loss"] = total_loss / max(n, 1)
        return metrics

    @torch.no_grad()
    def evaluate(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        y_true_all, y_pred_all = [], []

        for batch in dataloader:
            theta = batch["theta"].to(self.device, non_blocking=True)
            alpha = batch["alpha"].to(self.device, non_blocking=True)
            beta  = batch["beta"].to(self.device, non_blocking=True)
            hbo   = batch["hbo"].to(self.device, non_blocking=True)
            hbr   = batch["hbr"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            outputs = self.model(theta, alpha, beta, hbo, hbr)
            loss = compute_mafinet_loss(outputs, labels, self.model.loss_weights)

            bs = labels.size(0)
            total_loss += loss.item() * bs

            pred = torch.argmax(outputs["logits_hy"], dim=1)
            y_true_all.extend(labels.detach().cpu().numpy().tolist())
            y_pred_all.extend(pred.detach().cpu().numpy().tolist())

        n = len(dataloader.dataset)
        metrics = compute_metrics(np.array(y_true_all), np.array(y_pred_all))
        metrics["loss"] = total_loss / max(n, 1)
        metrics["y_true"] = y_true_all
        metrics["y_pred"] = y_pred_all
        return metrics

    def fit(self, train_loader, val_loader, epochs):
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        best_acc = -float("inf")
        best_state = None
        wait = 0
        train_times = []
        for epoch in range(epochs):
            start = time.time()
            self.train_epoch(train_loader)
            train_times.append(time.time() - start)
            val_acc = self.evaluate(val_loader)["class_acc"]
            self.scheduler.step(val_acc)
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {key: value.detach().cpu().clone()
                              for key, value in self.model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            print(f"Epoch {epoch + 1:03d} | Val Acc: {val_acc:.4f} | Best Val Acc: {best_acc:.4f}")
            if wait >= 20:
                break

        self.model.load_state_dict(best_state)
        return best_acc, float(np.mean(train_times))

    @torch.no_grad()
    def measure_inference_time(self, dataloader, warmup=10):
        self.model.eval()
        total_infer_time = 0.0
        total_samples = 0

        warmup_done = 0
        for batch in dataloader:
            theta = batch["theta"].to(self.device, non_blocking=True)
            alpha = batch["alpha"].to(self.device, non_blocking=True)
            beta  = batch["beta"].to(self.device, non_blocking=True)
            hbo   = batch["hbo"].to(self.device, non_blocking=True)
            hbr   = batch["hbr"].to(self.device, non_blocking=True)

            _ = self.model(theta, alpha, beta, hbo, hbr)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            warmup_done += 1
            if warmup_done >= warmup:
                break

        for batch in dataloader:
            theta = batch["theta"].to(self.device, non_blocking=True)
            alpha = batch["alpha"].to(self.device, non_blocking=True)
            beta  = batch["beta"].to(self.device, non_blocking=True)
            hbo   = batch["hbo"].to(self.device, non_blocking=True)
            hbr   = batch["hbr"].to(self.device, non_blocking=True)

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            start = time.time()
            _ = self.model(theta, alpha, beta, hbo, hbr)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            end = time.time()

            total_infer_time += (end - start)
            total_samples += theta.size(0)

        return (total_infer_time / max(total_samples, 1)) * 1000.0


def load_raw_trials_fb(npz_path, eeg_fs=None, fnirs_fs=None):
    with np.load(npz_path, allow_pickle=True) as data:
        keys = list(data.keys())
        print(f"[INFO] Loading intact trials from {os.path.basename(npz_path)}")

        if "eeg_5bands" not in data:
            raise KeyError(f"Cannot find 'eeg_5bands' in keys: {keys}")
        if "hbo" not in data or "hbr" not in data:
            raise KeyError(f"Cannot find 'hbo'/'hbr' in keys: {keys}")
        if "label" not in data:
            raise KeyError(f"Cannot find 'label' in keys: {keys}")

        eeg_5b = np.asarray(data["eeg_5bands"], dtype=np.float32)  # (N_trials, 5, C_eeg, Te)
        hbo = np.asarray(data["hbo"], dtype=np.float32)            # (N_trials, 36, Tf)
        hbr = np.asarray(data["hbr"], dtype=np.float32)            # (N_trials, 36, Tf)
        labels_raw = data["label"]

        eeg_fs_file = float(np.array(data["eeg_fs"]).item()) if "eeg_fs" in data else 200.0
        fnirs_fs_file = float(np.array(data["fnirs_fs"]).item()) if "fnirs_fs" in data else 10.0

        eeg_fs_final = float(eeg_fs) if eeg_fs is not None else eeg_fs_file
        fnirs_fs_final = float(fnirs_fs) if fnirs_fs is not None else fnirs_fs_file

        meta = {
            "eeg_channels": eeg_5b.shape[2],
            "fnirs_channels": hbo.shape[1],
            "eeg_fs": eeg_fs_final,
            "fnirs_fs": fnirs_fs_final,
            "n_trials": eeg_5b.shape[0],
            "n_bands": eeg_5b.shape[1],
        }

    n_trials = eeg_5b.shape[0]
    labels = ensure_label_shape(labels_raw, n_trials)
    return eeg_5b, hbo, hbr, labels, meta


# ================= 单被试运行（保留 Trial 维度 → 按 Trial 分折 → 各自滑窗 → 各自展平） =================
def run_one_subject_fb(npz_path, epochs=300, seed=SEED, n_splits=10, batch_size=16,
                       eeg_fs=200, fnirs_fs=10, win_sec=10, step_sec=0.5, max_windows=5):
    subject = os.path.basename(npz_path)

    eeg_5b_raw, hbo_raw, hbr_raw, labels_raw, meta = load_raw_trials_fb(
        npz_path=npz_path,
        eeg_fs=eeg_fs,
        fnirs_fs=fnirs_fs,
    )

    n_trials = len(labels_raw)
    actual_eeg_channels = int(meta["eeg_channels"])
    target_eeg_channels = ((actual_eeg_channels + 2) // 3) * 3
    f_ch = int(meta["fnirs_channels"])

    print(f"\n[INFO] === Running Mode: MAFINet ===")
    print(f"[INFO] Subject: {subject} | Total Trials: {n_trials}")
    print(f"[INFO] EEG fs={meta['eeg_fs']}, fNIRS fs={meta['fnirs_fs']}")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_results = {}
    prediction_results = {}

    def make_dataset(trial_indices):
        ew, ow, rw, n_wins = sliding_windows_dual(
            eeg_5b_raw[trial_indices], hbo_raw[trial_indices], hbr_raw[trial_indices],
            eeg_fs=meta["eeg_fs"], fnirs_fs=meta["fnirs_fs"],
            win_sec=win_sec, step_sec=step_sec, max_windows=max_windows,
        )
        if n_wins <= 0:
            raise ValueError("No valid sliding windows were generated in this partition.")
        return MAFINetDataset(
            ew.reshape(-1, *ew.shape[2:]), ow.reshape(-1, *ow.shape[2:]),
            rw.reshape(-1, *rw.shape[2:]), np.repeat(labels_raw[trial_indices], n_wins),
            target_eeg_channels=target_eeg_channels,
        )

    for fold, (outer_train_idx, test_trial_idx) in enumerate(kf.split(np.arange(n_trials)), start=1):
        train_trial_idx, val_trial_idx = train_test_split(
            outer_train_idx, test_size=0.2, random_state=seed + fold,
            stratify=labels_raw[outer_train_idx],
        )
        train_loader = DataLoader(make_dataset(train_trial_idx), batch_size=batch_size,
                                  shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(make_dataset(val_trial_idx), batch_size=batch_size,
                                shuffle=False, num_workers=0, pin_memory=True)
        test_loader = DataLoader(make_dataset(test_trial_idx), batch_size=batch_size,
                                 shuffle=False, num_workers=0, pin_memory=True)

        model = MAFINet(e_ch=target_eeg_channels, f_ch=f_ch, num_classes=2).to(device)
        trainer = Trainer(model, lr=1e-3, weight_decay=1e-4, device=device)

        best_val_acc, avg_train_time = trainer.fit(train_loader, val_loader, epochs)

        final_result = trainer.evaluate(test_loader)
        inference_time_ms = trainer.measure_inference_time(test_loader)

        print(
            f"Fold {fold:02d} | Best Val Acc: {best_val_acc:.4f} | Test Acc: {final_result['class_acc']:.4f} | "
            f"Infer(ms/sample): {inference_time_ms:.4f}"
        )

        fold_dict = {
            'class_acc': final_result['class_acc'],
            'class_f1': final_result['class_f1'],
            'class_precision': final_result['class_precision'],
            'class_recall': final_result['class_recall'],
            'loss': final_result['loss'],
            'train_time_sec_per_epoch': avg_train_time,
            'inference_time_ms_per_sample': inference_time_ms,
            'best_val_acc': best_val_acc,
        }
        fold_dict.update(evaluate_temporal_lag(
            trainer.model, test_loader.dataset, fnirs_fs=meta["fnirs_fs"], batch_size=batch_size,
        ))
        fold_results[f'fold_{fold}'] = fold_dict

        prediction_results[f'fold_{fold}'] = {
            'y_true': final_result['y_true'],
            'y_pred': final_result['y_pred'],
            'class_acc': final_result['class_acc'],
            'class_f1': final_result['class_f1'],
            'class_precision': final_result['class_precision'],
            'class_recall': final_result['class_recall'],
        }

    return subject, fold_results, prediction_results


# ================= 跨被试留一法（Leave-One-Subject-Out） =================
def align_eeg_channels(ew, target_c):
    cur_c = ew.shape[2]
    if cur_c == target_c:
        return ew
    if cur_c < target_c:
        return np.pad(ew, ((0, 0), (0, 0), (0, target_c - cur_c), (0, 0)), mode='constant')
    return ew[:, :, :target_c, :].copy()


def run_cross_subject_fb(files, epochs=300, seed=SEED, batch_size=16,
                         eeg_fs=200, fnirs_fs=10, win_sec=10, step_sec=0.5, max_windows=5):
    """跨被试留一法"""
    all_subject_data = []
    for f in files:
        eeg_5b, hbo, hbr, labels, meta = load_raw_trials_fb(
            npz_path=f, eeg_fs=eeg_fs, fnirs_fs=fnirs_fs
        )
        all_subject_data.append({
            "name": os.path.basename(f),
            "eeg_5b": eeg_5b, "hbo": hbo, "hbr": hbr,
            "labels": labels, "meta": meta
        })

    if len(all_subject_data) < 3:
        raise ValueError("LOSO requires at least three participants for separate training, validation and testing.")

    fnirs_channels = [int(d["meta"]["fnirs_channels"]) for d in all_subject_data]
    if len(set(fnirs_channels)) != 1:
        raise ValueError(f"fNIRS channel numbers mismatch across subjects: {set(fnirs_channels)}")
    f_ch = fnirs_channels[0]

    print(f"[INFO] === Running Mode: LOSO (Cross-Subject) ===")
    print(f"[INFO] Subjects: {len(all_subject_data)} | f_ch={f_ch}")

    final_results, final_predictions = {}, {}
    loo = LeaveOneOut()

    def make_dataset(indices, target_eeg_channels):
        eeg_windows, hbo_windows, hbr_windows, labels = [], [], [], []
        for idx in indices:
            subject = all_subject_data[idx]
            meta = subject["meta"]
            ew, ow, rw, n_wins = sliding_windows_dual(
                subject["eeg_5b"], subject["hbo"], subject["hbr"],
                eeg_fs=meta["eeg_fs"], fnirs_fs=meta["fnirs_fs"],
                win_sec=win_sec, step_sec=step_sec, max_windows=max_windows,
            )
            if n_wins <= 0:
                raise ValueError(f"No valid windows for {subject['name']}.")
            eeg_windows.append(align_eeg_channels(ew.reshape(-1, *ew.shape[2:]), target_eeg_channels))
            hbo_windows.append(ow.reshape(-1, *ow.shape[2:]))
            hbr_windows.append(rw.reshape(-1, *rw.shape[2:]))
            labels.append(np.repeat(subject["labels"], n_wins))
        return MAFINetDataset(
            np.concatenate(eeg_windows), np.concatenate(hbo_windows),
            np.concatenate(hbr_windows), np.concatenate(labels),
            target_eeg_channels=target_eeg_channels,
        )

    for fold, (outer_train_idx, test_idx) in enumerate(loo.split(all_subject_data), start=1):
        val_idx = np.random.default_rng(seed + fold).choice(outer_train_idx, size=1, replace=False)
        train_idx = outer_train_idx[outer_train_idx != val_idx[0]]
        eeg_channels = max(all_subject_data[idx]["meta"]["eeg_channels"] for idx in outer_train_idx)
        target_eeg_channels = ((eeg_channels + 2) // 3) * 3
        test_name = all_subject_data[test_idx[0]]["name"]
        val_name = all_subject_data[val_idx[0]]["name"]
        print(f"\n>>> LOSO Fold: Validation on {val_name} | Testing on {test_name}")
        train_loader = DataLoader(make_dataset(train_idx, target_eeg_channels), batch_size=batch_size,
                                  shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(make_dataset(val_idx, target_eeg_channels), batch_size=batch_size,
                                shuffle=False, num_workers=0, pin_memory=True)
        test_loader = DataLoader(make_dataset(test_idx, target_eeg_channels), batch_size=batch_size,
                                 shuffle=False, num_workers=0, pin_memory=True)

        model = MAFINet(e_ch=target_eeg_channels, f_ch=f_ch, num_classes=2).to(device)
        trainer = Trainer(model, lr=1e-3, weight_decay=1e-4, device=device)

        best_val_acc, _ = trainer.fit(train_loader, val_loader, epochs)
        final_result = trainer.evaluate(test_loader)
        final_results[test_name] = {
            'class_acc': final_result['class_acc'],
            'class_f1': final_result['class_f1'],
            'class_precision': final_result['class_precision'],
            'class_recall': final_result['class_recall'],
            'loss': final_result['loss'],
            'best_val_acc': best_val_acc,
        }
        final_results[test_name].update(evaluate_temporal_lag(
            trainer.model, test_loader.dataset,
            fnirs_fs=all_subject_data[test_idx[0]]["meta"]["fnirs_fs"], batch_size=batch_size,
        ))
        final_predictions[test_name] = {
            key: final_result[key] for key in
            ('y_true', 'y_pred', 'class_acc', 'class_f1', 'class_precision', 'class_recall')
        }
        print(f"Test Acc: {final_result['class_acc']:.4f} | Best Val Acc: {best_val_acc:.4f}")

    return final_results, final_predictions


def save_temporal_lag_csv(path, task, protocol, seed, subject_folds):
    """写出逐受试者、逐测试折和逐偏移的窗口级准确率。"""
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "protocol", "seed", "subject", "fold",
                         "offset_seconds", "accuracy_pct"))
        for subject, folds in subject_folds.items():
            for fold, scores in folds.items():
                for shift_sec in TEMPORAL_SHIFTS_SEC:
                    accuracy = scores[f"lag_{shift_sec:+d}s_acc"]
                    writer.writerow((task, protocol, seed, subject, fold, shift_sec, accuracy * 100))


def main():
    parser = argparse.ArgumentParser(description="Train and test MAFINet with test-time fNIRS shifts.")
    parser.add_argument("--task", choices=("MI", "MA"), default="MI")
    parser.add_argument("--input-dir", help="Directory of preprocessed participant NPZ files.")
    parser.add_argument("--output-dir", default="temporal_lag_results")
    args = parser.parse_args()

    set_seed(SEED)
    input_dir = args.input_dir or os.path.join(
        r"E:\桌面\STA-Net-main\preprocessing\mami_npz", f"5Band-12S-{args.task}",
    )

    files = sorted(glob.glob(os.path.join(input_dir, "*.npz")))
    if len(files) == 0:
        raise FileNotFoundError(f"No npz files found in {input_dir}")

    window_sizes = [10]
    total_trial_time = 12.0
    target_windows = 5

    for w in window_sizes:
        step_sec = (total_trial_time - w) / (target_windows - 1)

        print(f"\n" + "="*60)
        print(f"[EXPERIMENT] Window Size: {w}s | Dynamic Step Size: {step_sec:.2f}s | Mode: {EXPERIMENT_MODE}")
        print(f"="*60 + "\n")

        if EXPERIMENT_MODE == "LOSO":
            loso_results, _ = run_cross_subject_fb(
                files,
                epochs=300,
                seed=SEED,
                batch_size=16,
                eeg_fs=200,
                fnirs_fs=10,
                win_sec=w,
                step_sec=step_sec,
                max_windows=target_windows
            )

            print(f"\n=== LOSO Results Summary (Window Size: {w}s) ===")
            acc_values = [m['class_acc'] for m in loso_results.values()]
            f1_values = [m['class_f1'] for m in loso_results.values()]
            print(f'[LOSO] Overall Accuracy: {np.mean(acc_values):.4f} ± {np.std(acc_values):.4f}')
            print(f'[LOSO] Overall F1-Score: {np.mean(f1_values):.4f} ± {np.std(f1_values):.4f}')
            subject_folds = {subject: {"loso": scores} for subject, scores in loso_results.items()}

        elif EXPERIMENT_MODE == "within_subject":
            all_results = {}

            for f in files:
                subject, fold_results, _ = run_one_subject_fb(
                    npz_path=f,
                    epochs=300,
                    seed=SEED,
                    n_splits=10,
                    batch_size=16,
                    eeg_fs=200,
                    fnirs_fs=10,
                    win_sec=w,
                    step_sec=step_sec,
                    max_windows=target_windows
                )
                all_results[subject] = fold_results

            # ---- Final Summary ----
            print(f"\n=== Final Results Summary (Window Size: {w}s) ===")
            final_acc_values = [fold['class_acc'] for res in all_results.values() for fold in res.values()]
            final_f1_values  = [fold['class_f1'] for res in all_results.values() for fold in res.values()]

            print(f'[MAFINet] Overall Accuracy:      {np.mean(final_acc_values):.4f} ± {np.std(final_acc_values):.4f}')
            print(f'[MAFINet] Overall F1-Score:      {np.mean(final_f1_values):.4f} ± {np.std(final_f1_values):.4f}')
            subject_folds = all_results

        else:
            raise ValueError(f"Unknown EXPERIMENT_MODE: {EXPERIMENT_MODE}")

        csv_path = os.path.join(
            args.output_dir, f"{args.task}_{EXPERIMENT_MODE}_seed{SEED}_w{w:g}s.csv",
        )
        save_temporal_lag_csv(csv_path, args.task, EXPERIMENT_MODE, SEED, subject_folds)
        print(f"Temporal-lag test accuracies saved to {csv_path}")


if __name__ == "__main__":
    main()
