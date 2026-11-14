
from sklearn.model_selection import KFold, LeaveOneOut
import os
import glob
import json
import time
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, cohen_kappa_score

# ================= 基础设置 =================
def set_seed(seed=929):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

# ================= 消融开关 =================
# USE_ROUTING = True  → 使用交叉耦合路由模块（完整模型）
# USE_ROUTING = False → 去掉路由模块，7 条分支特征直接拼接（消融对照）
USE_ROUTING = True

# [消融] 主干网络一键切换
# USE_COMPLEX_BACKBONE = True  → 使用 CNet（co-attention + 多尺度扩张卷积，完整模型）
# USE_COMPLEX_BACKBONE = False → 使用 CNet_plain（最简基线，去掉注意力与多粒度残W差，消融对照）
USE_COMPLEX_BACKBONE = True

# [消融] 深度监督策略
# USE_DEEP_SUPERVISION = True  → 计算 7 条辅助分支损失（完整模型）
# USE_DEEP_SUPERVISION = False → 去掉辅助损失，只保留主头损失（消融对照）
USE_DEEP_SUPERVISION = True

# ================= 实验模式开关 =================
# EXPERIMENT_MODE = "LOSO"           → 跨被试留一法（Leave-One-Subject-Out，每个被试轮流作测试集）
# EXPERIMENT_MODE = "within_subject" → 个体内十折交叉验证（原十折逻辑）
EXPERIMENT_MODE = "within_subject"

# ================= 通用工具 =================
def compute_metrics(y_true_idx, y_pred_idx):
    return {
        "class_acc": accuracy_score(y_true_idx, y_pred_idx),
        "class_f1": f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0),
        "class_precision": precision_score(y_true_idx, y_pred_idx, average="macro", zero_division=0),
        "class_recall": recall_score(y_true_idx, y_pred_idx, average="macro", zero_division=0),
        "class_kappa": cohen_kappa_score(y_true_idx, y_pred_idx),
    }

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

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


# ================= 数据预处理：同步切窗（EEG 5bands + fNIRS HbO/HbR） =================
def sliding_windows_dual(eeg_5bands, hbo, hbr, eeg_fs=200, fnirs_fs=10, win_sec=3, step_sec=1, max_windows=10):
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


class FB_IIMCNetDataset(Dataset):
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
# ================= 跨模态主干 (CNet) =================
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

class CNet(nn.Module):
    def __init__(self, in_c):
        super().__init__()
        self.co_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_c, in_c // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_c // 4, in_c, kernel_size=1),
            nn.Sigmoid()
        )
        self.layer1 = CBR(in_c, in_c * 2, kernel_size=7, stride=2, padding=3)
        self.layer2_ms = MultiScaleDilatedCBR(in_c * 2, in_c * 4)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
    def forward(self, x):
        attn = self.co_attention(x)
        x = x * attn
        x = self.layer1(x)
        x = self.layer2_ms(x)
        x = self.avgpool(x)
        return x.flatten(1)
    
# ================= 消融对照：最简基线主干 (CNet_plain) =================
class CNet_plain(nn.Module):
    def __init__(self, in_c):
        super().__init__()
        self.layer1 = CBR(in_c, in_c * 2, kernel_size=7, stride=2, padding=3)
        self.layer2 = CBR(in_c * 2, in_c * 4, kernel_size=3, stride=1, padding=1)
        self.avgpool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        return x.flatten(1)

# ================= 交叉耦合路由模块 (CrossBranchCouplingRouting) =================
class CrossBranchCouplingRouting(nn.Module):
    def __init__(self, dim_ef, dim_ff, d_model=128, n_heads=4):
        super().__init__()
        # 1. 统一维度投影 (将不同维度的特征映射到同一潜在空间)
        self.proj_ef = nn.Linear(dim_ef, d_model)
        self.proj_ff = nn.Linear(dim_ff, d_model)
        
        # 2. 多头自注意力 (评估 7 个 Token 的交叉耦合关系)
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
        self.layer_norm = nn.LayerNorm(d_model)
        
        # 3. 重要性打分投影
        self.score_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(inplace=True),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, f_to, f_ao, f_bo, f_tr, f_ar, f_br, f_or):
        # 投影到共享空间 (B, 1, 128)
        t_to = self.proj_ef(f_to).unsqueeze(1)
        t_ao = self.proj_ef(f_ao).unsqueeze(1)
        t_bo = self.proj_ef(f_bo).unsqueeze(1)
        t_tr = self.proj_ef(f_tr).unsqueeze(1)
        t_ar = self.proj_ef(f_ar).unsqueeze(1)
        t_br = self.proj_ef(f_br).unsqueeze(1)
        t_or = self.proj_ff(f_or).unsqueeze(1)
        
        # 堆叠为 Token 序列: Shape (B, 7, 128)
        tokens = torch.cat([t_to, t_ao, t_bo, t_tr, t_ar, t_br, t_or], dim=1)
        
        # 多头自注意力计算全局特征上下文
        attn_out, _ = self.self_attn(tokens, tokens, tokens)
        tokens = self.layer_norm(tokens + attn_out)
        
        # 计算 7 个分支的重要性得分: Shape (B, 7, 1) -> (B, 7)
        scores = self.score_proj(tokens).squeeze(-1)
        
        # [修改点1] 原为 F.softmax(scores, dim=-1)：softmax 的"和为1"约束会让 7 个分支零和竞争，
        # 判别力最强的分支会挤压其余分支、把次要分支压到接近 0，在需要多分支互补的数据集上导致准确率下降。
        # 改为 sigmoid 独立门控：每个分支独立取值 (0,1)，互不挤压，消除零和竞争。
        routing_weights = torch.sigmoid(scores)
        
        return routing_weights

# ================= 主模型：纯 Inter-Net 融合网络带自适应路由 =================
class FB_IIMCNet(nn.Module):
    def __init__(self, e_ch=30, f_ch=36, num_classes=2, use_routing=True):
        super().__init__()
        self.e_ch = e_ch
        self.f_ch = f_ch
        # [消融] 是否使用交叉耦合路由模块；False 时跳过路由，7 条分支特征直接拼接
        self.use_routing = use_routing

        # 仅保留跨模态分支 (Inter-modality branches)
        # [消融] 主干网络一键切换：CNet（完整）↔ CNet_plain（最简基线对照）
        backbone = CNet if USE_COMPLEX_BACKBONE else CNet_plain
        self.cnet_theta_o = backbone(e_ch + f_ch)
        self.cnet_alpha_o = backbone(e_ch + f_ch)
        self.cnet_beta_o  = backbone(e_ch + f_ch)
        self.cnet_theta_r = backbone(e_ch + f_ch)
        self.cnet_alpha_r = backbone(e_ch + f_ch)
        self.cnet_beta_r  = backbone(e_ch + f_ch)
        self.cnet_or      = backbone(f_ch + f_ch)

        dim_c_ef = (e_ch + f_ch) * 4
        dim_c_ff = (f_ch + f_ch) * 4

        # 引入动态特征路由模块（[消融] use_routing=False 时不实例化，参数更少，便于对照）
        self.feature_routing = (
            CrossBranchCouplingRouting(dim_ef=dim_c_ef, dim_ff=dim_c_ff, d_model=128, n_heads=4)
            if self.use_routing else None
        )

        # 辅助监督分类头 (对原始未加权的特征独立施加分类，保证损失评估客观)
        self.head_theta_o = nn.Linear(dim_c_ef, num_classes)
        self.head_alpha_o = nn.Linear(dim_c_ef, num_classes)
        self.head_beta_o  = nn.Linear(dim_c_ef, num_classes)
        self.head_theta_r = nn.Linear(dim_c_ef, num_classes)
        self.head_alpha_r = nn.Linear(dim_c_ef, num_classes)
        self.head_beta_r  = nn.Linear(dim_c_ef, num_classes)
        self.head_or      = nn.Linear(dim_c_ff, num_classes)

        # 全局融合分类头 (处理动态加权后的特征)
        self.total_dim = dim_c_ef * 6 + dim_c_ff
        # [修改点3-改] 原为 nn.Sequential(nn.Tanh(), nn.Linear(...))：
        # Tanh 在 |x|>2 时饱和、梯度趋 0，且与 (0.5+w) 的特征放大相互矛盾（放大→更饱和→梯度消失）。
        # 改为 LayerNorm + Linear：LayerNorm 归一化拼接特征，训练更稳、不会饱和。
        self.head_hy = nn.Sequential(nn.LayerNorm(self.total_dim), nn.Linear(self.total_dim, num_classes))
        
        # AM-ADS 核心参数动态分配 (7个跨模态辅助分支损失缩放)
        self.loss_weights = nn.Parameter(torch.zeros(7))

    def forward(self, theta, alpha, beta, hbo, hbr):
        # 统一采样率对齐
        hbo_int = F.interpolate(hbo, size=theta.size(-1), mode="linear", align_corners=True)
        hbr_int = F.interpolate(hbr, size=theta.size(-1), mode="linear", align_corners=True)

        # 1. 仅进行 Inter-modality 配对提取
        f_to = self.cnet_theta_o(torch.cat([theta, hbo_int], 1))
        f_ao = self.cnet_alpha_o(torch.cat([alpha, hbo_int], 1))
        f_bo = self.cnet_beta_o(torch.cat([beta, hbo_int], 1))
        f_tr = self.cnet_theta_r(torch.cat([theta, hbr_int], 1))
        f_ar = self.cnet_alpha_r(torch.cat([alpha, hbr_int], 1))
        f_br = self.cnet_beta_r(torch.cat([beta, hbr_int], 1))
        f_or = self.cnet_or(torch.cat([hbo_int, hbr_int], 1)) 

        # 2. [消融] 有/无路由模块切换：use_routing=False 时跳过路由，直接拼接原始特征
        if self.use_routing:
            # 传入路由模块获取动态加权系数 (B, 7)
            routing_weights = self.feature_routing(f_to, f_ao, f_bo, f_tr, f_ar, f_br, f_or)

            # 3. [修改点2-改] 原为 f_to * routing_weights[:, 0:1]（纯乘性门控，sigmoid∈(0,1) 会整体压小特征）；
            # 曾改为 (1 + w)（范围 (1,2)），但那样只放大、无法抑制，失去"路由"的抑制能力。
            # 现改为 (0.5 + w)：w∈(0,1) → 系数∈(0.5,1.5)，既能压到 0.5 倍(保留抑制能力)又能提到 1.5 倍；
            # 且 sigmoid(0)=0.5 时系数=1.0，训练开局特征幅度不变，更稳定。
            f_to_w = f_to * (0.5 + routing_weights[:, 0:1])
            f_ao_w = f_ao * (0.5 + routing_weights[:, 1:2])
            f_bo_w = f_bo * (0.5 + routing_weights[:, 2:3])
            f_tr_w = f_tr * (0.5 + routing_weights[:, 3:4])
            f_ar_w = f_ar * (0.5 + routing_weights[:, 4:5])
            f_br_w = f_br * (0.5 + routing_weights[:, 5:6])
            f_or_w = f_or * (0.5 + routing_weights[:, 6:7])

            # 4. 全局融合拼接 (基于加权后特征)
            f_all = torch.cat([f_to_w, f_ao_w, f_bo_w, f_tr_w, f_ar_w, f_br_w, f_or_w], dim=1)
        else:
            # [消融] 去掉路由：7 条分支原始特征直接拼接，不乘任何权重
            routing_weights = None
            f_all = torch.cat([f_to, f_ao, f_bo, f_tr, f_ar, f_br, f_or], dim=1)

        # 构建输出字典：辅助输出使用的是原始非加权特征，确保 AM-ADS 损失的评估稳定性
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
        # [修改点4-增] 额外返回路由权重，供熵正则使用（仅 use_routing=True 时存在）
        if self.use_routing:
            out_dict["routing_weights"] = routing_weights
        return out_dict


# ================= 动态消融损失函数 =================
def compute_amads_loss(outputs, labels, loss_params, entropy_lambda=0.01):
    # 仅保留跨模态的7个头进行深度监督计算
    keys_aux = ["l_to", "l_ao", "l_bo", "l_tr", "l_ar", "l_br", "l_or"]

    total_loss = F.cross_entropy(outputs["logits_hy"], labels)

    # [消融] USE_DEEP_SUPERVISION=False 时跳过 7 条辅助损失，只保留主头损失（辅助头保留，参数量不变）
    if USE_DEEP_SUPERVISION:
        # dynamic_weights_aux = 0.1 + 0.4 * torch.sigmoid(loss_params)
        dynamic_weights_aux = 0.0 + 0.5 * torch.sigmoid(loss_params)
        for i, k in enumerate(keys_aux):
            total_loss += dynamic_weights_aux[i] * F.cross_entropy(outputs[k], labels)

    # 把 7 个 sigmoid 权重归一化成概率分布 p，最小化其熵：
    #   均匀(全相等)=熵最大(log7≈1.95)，熵越小说明 7 个分支权重分化越明显。
    # 加 "+entropy_lambda * 熵" 即最小化熵；系数取小值(0.01)，避免把分布推成 one-hot。
    # [消融] use_routing=False 时 outputs 里没有 routing_weights，跳过熵正则
    if "routing_weights" in outputs:
        routing_weights = outputs["routing_weights"]          # (B, 7)
        p = routing_weights / (routing_weights.sum(dim=-1, keepdim=True) + 1e-8)
        entropy = -(p * torch.log(p + 1e-8)).sum(dim=-1)      # (B,)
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
            
            loss = compute_amads_loss(outputs, labels, self.model.loss_weights)
            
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
            loss = compute_amads_loss(outputs, labels, self.model.loss_weights)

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

    @torch.no_grad()
    def measure_inference_time(self, dataloader, warmup=10):
        self.model.eval()
        total_infer_time = 0.0
        total_samples = 0

        # warmup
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

        # timing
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


# ================= 保存 =================
def save_results_add(results, filename='results.xlsx'):
    all_rows = []
    extra_metrics = ['train_time_sec_per_epoch', 'inference_time_ms_per_sample', 'best_acc']

    for subject, fold_results in results.items():
        class_acc_list = [fold['class_acc'] for fold in fold_results.values()]
        class_f1_list = [fold['class_f1'] for fold in fold_results.values()]
        class_precision_list = [fold['class_precision'] for fold in fold_results.values()]
        class_recall_list = [fold['class_recall'] for fold in fold_results.values()]
        class_kappa_list = [fold['class_kappa'] for fold in fold_results.values()]

        avg_row = {
            'Subject': subject,
            'Fold': 'Average',
            'class_acc': np.mean(class_acc_list),
            'class_acc_std': np.std(class_acc_list),
            'class_f1': np.mean(class_f1_list),
            'class_f1_std': np.std(class_f1_list),
            'class_precision': np.mean(class_precision_list),
            'class_precision_std': np.std(class_precision_list),
            'class_recall': np.mean(class_recall_list),
            'class_recall_std': np.std(class_recall_list),
            'class_kappa': np.mean(class_kappa_list),
            'class_kappa_std': np.std(class_kappa_list),
        }

        for metric in extra_metrics:
            values = [fold[metric] for fold in fold_results.values()]
            avg_row[metric] = np.mean(values)
            avg_row[f'{metric}_std'] = np.std(values)

        for fold_name, fold_metrics in fold_results.items():
            row = {'Subject': subject, 'Fold': fold_name}
            row.update(fold_metrics)
            all_rows.append(row)

        all_rows.append(avg_row)

    df = pd.DataFrame(all_rows)
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Sheet1')
        worksheet = writer.sheets['Sheet1']
        for col in worksheet.columns:
            worksheet.column_dimensions[col[0].column_letter].width = 20
    print(f"Results saved to {filename}")


def save_predictions_to_excel(all_predictions, save_path='prediction_labels.xlsx'):
    rows = []
    for subject, fold_data in all_predictions.items():
        for fold_name, info in fold_data.items():
            rows.append({
                'Subject': subject,
                'Fold': fold_name,
                'class_acc': info.get('class_acc', np.nan),
                'class_f1': info.get('class_f1', np.nan),
                'class_precision': info.get('class_precision', np.nan),
                'class_recall': info.get('class_recall', np.nan),
                'class_kappa': info.get('class_kappa', np.nan),
                'y_true': json.dumps(info.get('y_true', []), ensure_ascii=False),
                'y_pred': json.dumps(info.get('y_pred', []), ensure_ascii=False)
            })
    df = pd.DataFrame(rows)
    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='PredictionLabels')
        worksheet = writer.sheets['PredictionLabels']
        for col in worksheet.columns:
            worksheet.column_dimensions[col[0].column_letter].width = 18
    print(f"Prediction labels saved to {save_path}")


# ================= 保存（跨被试 LOSO 版） =================
def save_results_loso(results, filename='results_loso.xlsx'):
    all_rows = []
    for subject, metrics in results.items():
        row = {'Subject': subject, 'Fold': 'LOSO'}
        row.update({k: v for k, v in metrics.items() if k not in ('y_true', 'y_pred')})
        all_rows.append(row)

    df = pd.DataFrame(all_rows)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    avg_row = df[numeric_cols].mean().to_dict()
    avg_row.update({'Subject': 'Average', 'Fold': ''})
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Sheet1')
        worksheet = writer.sheets['Sheet1']
        for col in worksheet.columns:
            worksheet.column_dimensions[col[0].column_letter].width = 20
    print(f"LOSO results saved to {filename}")


def save_predictions_loso(all_predictions, save_path='prediction_labels_loso.xlsx'):
    rows = []
    for subject, info in all_predictions.items():
        rows.append({
            'Subject': subject,
            'Fold': 'LOSO',
            'class_acc': info.get('class_acc', np.nan),
            'class_f1': info.get('class_f1', np.nan),
            'class_precision': info.get('class_precision', np.nan),
            'class_recall': info.get('class_recall', np.nan),
            'class_kappa': info.get('class_kappa', np.nan),
            'y_true': json.dumps(info.get('y_true', []), ensure_ascii=False),
            'y_pred': json.dumps(info.get('y_pred', []), ensure_ascii=False)
        })
    df = pd.DataFrame(rows)
    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='PredictionLabels')
        worksheet = writer.sheets['PredictionLabels']
        for col in worksheet.columns:
            worksheet.column_dimensions[col[0].column_letter].width = 18
    print(f"LOSO prediction labels saved to {save_path}")


# ================= 数据加载（FB 5bands npz） =================
def load_one_npz_fb(npz_path, eeg_fs=None, fnirs_fs=None, win_sec=3, step_sec=1, max_windows=10):
    with np.load(npz_path, allow_pickle=True) as data:
        keys = list(data.keys())
        print(f"[INFO] Loading {os.path.basename(npz_path)}")

        if "eeg_5bands" not in data:
            raise KeyError(f"Cannot find 'eeg_5bands' in keys: {keys}")
        if "hbo" not in data or "hbr" not in data:
            raise KeyError(f"Cannot find 'hbo'/'hbr' in keys: {keys}")
        if "label" not in data:
            raise KeyError(f"Cannot find 'label' in keys: {keys}")

        eeg_5b = data["eeg_5bands"]  # (N,5,C_eeg,Te)
        hbo = data["hbo"]  # (N,36,Tf)
        hbr = data["hbr"]  # (N,36,Tf)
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

    ew, ow, rw, n_wins = sliding_windows_dual(
        eeg_5b, hbo, hbr,
        eeg_fs=eeg_fs_final, fnirs_fs=fnirs_fs_final,
        win_sec=win_sec, step_sec=step_sec,
        max_windows=max_windows
    )

    if n_wins <= 0:
        raise ValueError("No valid sliding windows were generated for this subject.")
    return ew, ow, rw, labels, n_wins, meta

# ================= 单被试运行 =================
def run_one_subject_fb(npz_path, epochs=20, seed=929, n_splits=10, batch_size=16,
                       eeg_fs=None, fnirs_fs=None, win_sec=3, step_sec=1, max_windows=10):
    subject = os.path.basename(npz_path)

    ew_raw, ow_raw, rw_raw, labels_raw, n_wins,meta = load_one_npz_fb(
        npz_path=npz_path,
        eeg_fs=eeg_fs,
        fnirs_fs=fnirs_fs,
        win_sec=win_sec,
        step_sec=step_sec,
        max_windows=max_windows
    )

    n_trials = len(labels_raw)
    actual_eeg_channels = int(meta["eeg_channels"])
    target_eeg_channels  = ((actual_eeg_channels + 2) // 3) * 3
    f_ch = int(meta["fnirs_channels"])

    print(f"\n[INFO] === Running Mode: ONLY_INTER | Routing: {'ON' if USE_ROUTING else 'OFF'} ===")
    print(f"[INFO] Subject: {subject}")
    print(f"[INFO] EEG fs={meta['eeg_fs']}, fNIRS fs={meta['fnirs_fs']}")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_results = {}
    prediction_results = {}

    for fold, (train_trial_idx, test_trial_idx) in enumerate(kf.split(np.arange(n_trials)), start=1):
        def flatten_trials(data, idx):
            selected = data[idx]  
            return selected.reshape(-1, *selected.shape[2:])  

        x_e_train = flatten_trials(ew_raw, train_trial_idx)
        x_o_train = flatten_trials(ow_raw, train_trial_idx)
        x_r_train = flatten_trials(rw_raw, train_trial_idx)
        y_train = np.repeat(labels_raw[train_trial_idx], n_wins)

        x_e_test = flatten_trials(ew_raw, test_trial_idx)
        x_o_test = flatten_trials(ow_raw, test_trial_idx)
        x_r_test = flatten_trials(rw_raw, test_trial_idx)
        y_test = np.repeat(labels_raw[test_trial_idx], n_wins)

        train_dataset = FB_IIMCNetDataset(x_e_train, x_o_train, x_r_train, y_train, target_eeg_channels=target_eeg_channels)
        test_dataset = FB_IIMCNetDataset(x_e_test, x_o_test, x_r_test, y_test, target_eeg_channels=target_eeg_channels)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        model = FB_IIMCNet(e_ch=target_eeg_channels, f_ch=f_ch, num_classes=2, use_routing=USE_ROUTING).to(device)
        trainer = Trainer(model, lr=1e-3, weight_decay=1e-4, device=device)

        epoch_train_times = []
        best_acc = 0.0
        best_state_dict = None
        patience = 20
        wait = 0

        for epoch in range(epochs):
            epoch_start = time.time()
            train_result = trainer.train_epoch(train_loader)
            epoch_time = time.time() - epoch_start
            epoch_train_times.append(epoch_time)

            eval_start = time.time()
            eval_result = trainer.evaluate(test_loader)
            eval_time = time.time() - eval_start
            current_lr = trainer.optimizer.param_groups[0]["lr"]

            trainer.scheduler.step(eval_result["class_acc"])

            print(f"Epoch {epoch + 1:03d} | Train: {epoch_time:.2f}s | Infer: {eval_time:.2f}s | Acc: {eval_result['class_acc']:.4f} | Best: {best_acc:.4f}")

            if eval_result["class_acc"] > best_acc:
                best_acc = eval_result["class_acc"]
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
            model.to(device)

        final_result = trainer.evaluate(test_loader)
        inference_time_ms = trainer.measure_inference_time(test_loader)
        avg_train_time = float(np.mean(epoch_train_times)) if len(epoch_train_times) > 0 else 0.0

        print(f"Fold {fold} Best Acc: {best_acc:.4f} | Final Acc: {final_result['class_acc']:.4f} | Infer(ms/sample): {inference_time_ms:.4f}")

        fold_results[f'fold_{fold}'] = {
            'class_acc': final_result['class_acc'],
            'class_f1': final_result['class_f1'],
            'class_precision': final_result['class_precision'],
            'class_recall': final_result['class_recall'],
            'class_kappa': final_result['class_kappa'],
            'loss': final_result['loss'],
            'train_time_sec_per_epoch': avg_train_time,
            'inference_time_ms_per_sample': inference_time_ms,
            'best_acc': best_acc
        }

        prediction_results[f'fold_{fold}'] = {
            'y_true': final_result['y_true'],
            'y_pred': final_result['y_pred'],
            'class_acc': final_result['class_acc'],
            'class_f1': final_result['class_f1'],
            'class_precision': final_result['class_precision'],
            'class_recall': final_result['class_recall'],
            'class_kappa': final_result['class_kappa']
        }

    return subject, fold_results, prediction_results

# ================= 跨被试留一法（Leave-One-Subject-Out） =================
def align_eeg_channels(ew, target_c):
    """ew: (N, B, C, T) → 将通道维(C)对齐到 target_c（不足补0，超出裁剪）"""
    cur_c = ew.shape[2]
    if cur_c == target_c:
        return ew
    if cur_c < target_c:
        return np.pad(ew, ((0, 0), (0, 0), (0, target_c - cur_c), (0, 0)), mode='constant')
    return ew[:, :, :target_c, :].copy()


def run_cross_subject_fb(files, epochs=300, seed=929, batch_size=16,
                         eeg_fs=200, fnirs_fs=10, win_sec=3, step_sec=1, max_windows=10):
    """跨被试留一法：每个被试轮流作为测试集，其余被试拼合训练。"""
    all_subject_data = []
    for f in files:
        ew, ow, rw, labels, n_wins, meta = load_one_npz_fb(
            npz_path=f,
            eeg_fs=eeg_fs,
            fnirs_fs=fnirs_fs,
            win_sec=win_sec,
            step_sec=step_sec,
            max_windows=max_windows
        )
        all_subject_data.append({
            "name": os.path.basename(f), "ew": ew, "ow": ow, "rw": rw,
            "labels": labels, "n_wins": n_wins, "meta": meta
        })

    # 统一 EEG 通道数（跨被试下不同被试通道数可能不同，取最大并向上取整到3的倍数）
    eeg_channels = [int(d["meta"]["eeg_channels"]) for d in all_subject_data]
    target_eeg_channels = ((max(eeg_channels) + 2) // 3) * 3

    # 统一 fNIRS 通道数（假设一致；不一致则报错）
    fnirs_channels = [int(d["meta"]["fnirs_channels"]) for d in all_subject_data]
    if len(set(fnirs_channels)) != 1:
        raise ValueError(f"fNIRS channel numbers mismatch across subjects: {set(fnirs_channels)}")
    f_ch = fnirs_channels[0]

    print(f"[INFO] === Running Mode: LOSO (Cross-Subject) | Routing: {'ON' if USE_ROUTING else 'OFF'} ===")
    print(f"[INFO] Subjects: {len(all_subject_data)} | target_eeg_channels={target_eeg_channels} | f_ch={f_ch}")

    final_results, final_predictions = {}, {}
    loo = LeaveOneOut()

    for train_idx, test_idx in loo.split(np.arange(len(all_subject_data))):
        tr_e, tr_o, tr_r, tr_y = [], [], [], []
        for idx in train_idx:
            d = all_subject_data[idx]
            tr_e.append(align_eeg_channels(d["ew"].reshape(-1, *d["ew"].shape[2:]), target_eeg_channels))
            tr_o.append(d["ow"].reshape(-1, *d["ow"].shape[2:]))
            tr_r.append(d["rw"].reshape(-1, *d["rw"].shape[2:]))
            tr_y.append(np.repeat(d["labels"], d["n_wins"]))

        test_sub = all_subject_data[test_idx[0]]
        te_e = align_eeg_channels(test_sub["ew"].reshape(-1, *test_sub["ew"].shape[2:]), target_eeg_channels)
        te_o = test_sub["ow"].reshape(-1, *test_sub["ow"].shape[2:])
        te_r = test_sub["rw"].reshape(-1, *test_sub["rw"].shape[2:])
        te_y = np.repeat(test_sub["labels"], test_sub["n_wins"])

        train_dataset = FB_IIMCNetDataset(
            np.concatenate(tr_e), np.concatenate(tr_o), np.concatenate(tr_r), np.concatenate(tr_y),
            target_eeg_channels=target_eeg_channels
        )
        test_dataset = FB_IIMCNetDataset(
            te_e, te_o, te_r, te_y, target_eeg_channels=target_eeg_channels
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        model = FB_IIMCNet(e_ch=target_eeg_channels, f_ch=f_ch, num_classes=2, use_routing=USE_ROUTING).to(device)
        trainer = Trainer(model, lr=1e-3, weight_decay=1e-4, device=device)

        best_acc, patience, wait, train_times = 0.0, 20, 0, []
        print(f"\n>>> LOSO Fold: Testing on {test_sub['name']}")

        for epoch in range(epochs):
            start_t = time.time()
            tr_res = trainer.train_epoch(train_loader)
            train_times.append(time.time() - start_t)
            ev_res = trainer.evaluate(test_loader)

            print(f"Epoch {epoch + 1:03d} | Acc: {ev_res['class_acc']:.4f} | Best: {best_acc:.4f} | Time: {train_times[-1]:.2f}s")

            trainer.scheduler.step(ev_res['class_acc'])
            if ev_res['class_acc'] > best_acc:
                best_acc, wait = ev_res['class_acc'], 0
                final_results[test_sub['name']] = {
                    'class_acc': ev_res['class_acc'],
                    'class_f1': ev_res['class_f1'],
                    'class_precision': ev_res['class_precision'],
                    'class_recall': ev_res['class_recall'],
                    'class_kappa': ev_res['class_kappa'],
                    'loss': ev_res['loss'],
                    'train_time_sec_per_epoch': float(np.mean(train_times)),
                    'best_acc': best_acc,
                }
                final_predictions[test_sub['name']] = {
                    'y_true': ev_res['y_true'],
                    'y_pred': ev_res['y_pred'],
                    'class_acc': ev_res['class_acc'],
                    'class_f1': ev_res['class_f1'],
                    'class_precision': ev_res['class_precision'],
                    'class_recall': ev_res['class_recall'],
                    'class_kappa': ev_res['class_kappa'],
                }
            else:
                wait += 1
                if wait >= patience:
                    break

        final_results[test_sub['name']]['inference_time_ms_per_sample'] = trainer.measure_inference_time(test_loader)

    return final_results, final_predictions

def main():
    program_start = time.time()
    set_seed(929)

    e_ch = 30   
    f_ch = 36

    if e_ch % 3 != 0:
        e_ch_adjusted = ((e_ch + 2) // 3) * 3 
        e_ch = e_ch_adjusted

    # ================= 模型参数量统计 =================
    _m = FB_IIMCNet(e_ch=e_ch, f_ch=f_ch, num_classes=2, use_routing=USE_ROUTING).to(device)
    _total_p, _train_p = count_parameters(_m)
    print(f"[INFO] 模型参数量: Total={_total_p:,}  Trainable={_train_p:,}")
    del _m

    current_work_dir = os.getcwd()
    # =================== 输出目录更改 ===================
    output_dir = r"E:\桌面\STA-Net-main\8.12中文CX-FBIIMCNet结果"
    os.makedirs(output_dir, exist_ok=True)
    print(f"[INFO] Current Task: ONLY_INTER (HBCI Dataset) | Mode: {EXPERIMENT_MODE}")
    print(f"[INFO] All output files will be saved to: {output_dir}")

    # ======= 数据目录 =======
    # input_dir = r"E:\桌面\STA-Net-main\preprocessing\mami_npz\5Band-12S-MA"
    input_dir = r"E:\桌面\STA-Net-main\preprocessing\mami_npz\5Band-12S-MI"
    # ==================================

    files = sorted(glob.glob(os.path.join(input_dir, "*.npz")))
    if len(files) == 0:
        raise FileNotFoundError(f"No npz files found in {input_dir}")

    window_sizes = [10]  
    total_trial_time = 12.0        
    target_windows = 5             
    
    for w in window_sizes:
        step_sec = (total_trial_time - w) / (target_windows - 1)
        
        print(f"\n" + "="*60)
        print(f"[EXPERIMENT] Running Window Size: {w}s | Dynamic Step Size: {step_sec:.2f}s | Mode: {EXPERIMENT_MODE}")
        print(f"="*60 + "\n")

        if EXPERIMENT_MODE == "LOSO":
            # ================= 跨被试留一法 =================
            loso_results, loso_predictions = run_cross_subject_fb(
                files,
                epochs=300,
                seed=929,
                batch_size=16,
                eeg_fs=200,
                fnirs_fs=10,
                win_sec=w,
                step_sec=step_sec,
                max_windows=target_windows
            )
            save_results_loso(loso_results, os.path.join(output_dir, f'loso_results_w{w}s.xlsx'))
            save_predictions_loso(loso_predictions, os.path.join(output_dir, f'loso_pred_labels_w{w}s.xlsx'))

            print(f"\n=== LOSO Results Summary (Window Size: {w}s) ===")
            acc_values = [m['class_acc'] for m in loso_results.values()]
            f1_values = [m['class_f1'] for m in loso_results.values()]
            kappa_values = [m['class_kappa'] for m in loso_results.values()]
            print(f'[LOSO] Overall Accuracy: {np.mean(acc_values):.4f} ± {np.std(acc_values):.4f}')
            print(f'[LOSO] Overall F1-Score: {np.mean(f1_values):.4f} ± {np.std(f1_values):.4f}')
            print(f'[LOSO] Overall Kappa:    {np.mean(kappa_values):.4f} ± {np.std(kappa_values):.4f}')

        elif EXPERIMENT_MODE == "within_subject":
            # ================= 个体内十折交叉验证 =================
            all_results = {}
            all_predictions = {}

            for f in files:
                subject, fold_results, prediction_results = run_one_subject_fb(
                    npz_path=f,
                    epochs=300,
                    seed=929,
                    n_splits=10,
                    batch_size=16,
                    eeg_fs=200,
                    fnirs_fs=10,
                    win_sec=w,
                    step_sec=step_sec,
                    max_windows=target_windows
                )
                all_results[subject] = fold_results
                all_predictions[subject] = prediction_results

                save_results_add(all_results, os.path.join(output_dir, f'inter_results_w{w}s.xlsx'))
                save_predictions_to_excel(all_predictions, os.path.join(output_dir, f'inter_pred_labels_w{w}s.xlsx'))

            # ---- Final Summary ----
            print(f"\n=== Final Results Summary (Window Size: {w}s) ===")
            final_acc_values = [fold['class_acc'] for res in all_results.values() for fold in res.values()]
            final_f1_values  = [fold['class_f1'] for res in all_results.values() for fold in res.values()]
            final_kappa_values = [fold['class_kappa'] for res in all_results.values() for fold in res.values()]

            print(f'[ONLY_INTER] Overall Accuracy: {np.mean(final_acc_values):.4f} ± {np.std(final_acc_values):.4f}')
            print(f'[ONLY_INTER] Overall F1-Score: {np.mean(final_f1_values):.4f} ± {np.std(final_f1_values):.4f}')
            print(f'[ONLY_INTER] Overall Kappa:    {np.mean(final_kappa_values):.4f} ± {np.std(final_kappa_values):.4f}')

            save_results_add(all_results, os.path.join(output_dir, f'final_results_w{w}s.xlsx'))
            save_predictions_to_excel(all_predictions, os.path.join(output_dir, f'final_pred_labels_w{w}s.xlsx'))

        else:
            raise ValueError(f"Unknown EXPERIMENT_MODE: {EXPERIMENT_MODE}")

    total_time = time.time() - program_start
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)
    print(f'\n=== Program Total Execution Time: {hours}h {minutes}min {seconds}s ===')


if __name__ == "__main__":
    main()