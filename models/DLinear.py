import torch
import torch.nn as nn
import torch.nn.functional as F


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block (Baseline: Moving Average)
    Returns a list of 2 components: [seasonal, trend]
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return [res, moving_mean]


class modwt_decomp(nn.Module):
    """
    Maximal Overlap Discrete Wavelet Transform (MODWT) using Haar filters.
    Returns a list of (level + 1) components: [D_1, D_2, ..., D_J, A_J]
    """
    def __init__(self, level=3):
        super(modwt_decomp, self).__init__()
        self.level = level
        self.register_buffer('low_filter', torch.tensor([0.5, 0.5]).view(1, 1, 2))
        self.register_buffer('high_filter', torch.tensor([-0.5, 0.5]).view(1, 1, 2))

    def forward(self, x):
        B, L, C = x.shape
        v = x.permute(0, 2, 1)
        components = []

        low_w = self.low_filter.expand(C, 1, 2)
        high_w = self.high_filter.expand(C, 1, 2)

        for j in range(self.level):
            dilation = 2 ** j
            v_padded = F.pad(v, (dilation, 0), mode='replicate')

            w_j = F.conv1d(v_padded, high_w, dilation=dilation, groups=C)
            v_j = F.conv1d(v_padded, low_w, dilation=dilation, groups=C)

            components.append(w_j.permute(0, 2, 1))
            v = v_j

        components.append(v.permute(0, 2, 1))
        return components


class CrossScaleInteraction(nn.Module):
    """
    Lightweight Cross-Scale Interaction Module (D_1 <-> D_2 <-> ... <-> A_J)
    applied before forecasting projection.
    Modes:
      - 'mlp': Pointwise non-linear residual MLP across K scales at every step t
      - 'gated_mix': Input-conditioned dynamic KxK mixing matrix from band energy/std
      - 'attention': Lightweight cross-scale self-attention over the K scale tokens
    All modes use zero-initialized residuals so training starts smoothly from identity.
    """
    def __init__(
        self,
        num_components,
        seq_len,
        mode='mlp',
        hidden_mult=4,
        attn_dim=32,
        dropout=0.1,
    ):
        super(CrossScaleInteraction, self).__init__()
        assert mode in ('mlp', 'gated_mix', 'attention'), f"Unknown cross-scale mode: {mode}"
        self.num_components = num_components
        self.seq_len = seq_len
        self.mode = mode

        if mode == 'mlp':
            hidden_dim = max(8, num_components * hidden_mult)
            self.norm = nn.LayerNorm(num_components)
            self.mlp = nn.Sequential(
                nn.Linear(num_components, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_components),
            )
            # Zero-init final projection -> exact identity at initialization
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        elif mode == 'gated_mix':
            hidden_dim = max(16, num_components * hidden_mult)
            # Input: [mean_abs, std] per band -> 2 * K features
            self.gate_net = nn.Sequential(
                nn.Linear(2 * num_components, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_components * num_components),
            )
            nn.init.zeros_(self.gate_net[-1].weight)
            nn.init.zeros_(self.gate_net[-1].bias)

        elif mode == 'attention':
            self.attn_dim = attn_dim
            self.q_proj = nn.Linear(seq_len, attn_dim, bias=False)
            self.k_proj = nn.Linear(seq_len, attn_dim, bias=False)
            self.dropout = nn.Dropout(dropout)
            # Learnable per-scale residual gate initialized to 0
            self.alpha = nn.Parameter(torch.zeros(1, num_components, 1))

        self.last_interaction_matrix = None  # Stored for visualization/analysis

    def forward(self, components):
        # components: list of K tensors, each [B, L, C]
        x = torch.stack(components, dim=-1)  # [B, L, C, K]
        B, L, C, K = x.shape

        if self.mode == 'mlp':
            out = x + self.mlp(self.norm(x))

        elif self.mode == 'gated_mix':
            # Summarize band energy and dispersion along the lookback window
            mean_abs = x.abs().mean(dim=1)                  # [B, C, K]
            std = x.std(dim=1, unbiased=False)              # [B, C, K]
            stats = torch.cat([mean_abs, std], dim=-1)      # [B, C, 2K]

            # Dynamic residual mixing matrix in (-1, 1)
            delta_m = torch.tanh(self.gate_net(stats)).view(B, C, K, K)
            self.last_interaction_matrix = (
                torch.eye(K, device=x.device).view(1, 1, K, K) + delta_m
            ).detach()

            # Cross-scale mixing: out[..., m] = x[..., m] + sum_k x[..., k] * delta_m[..., k, m]
            delta = torch.einsum('blck,bckm->blcm', x, delta_m)
            out = x + delta

        elif self.mode == 'attention':
            # Treat K wavelet components as K tokens of length L
            c = x.permute(0, 2, 3, 1).reshape(B * C, K, L)  # [B*C, K, L]

            # Standardize each scale along time so A_J does not dominate dot products
            c_mean = c.mean(dim=-1, keepdim=True)
            c_std = c.std(dim=-1, keepdim=True, unbiased=False) + 1e-5
            c_norm = (c - c_mean) / c_std

            q = self.q_proj(c_norm)  # [B*C, K, d]
            k = self.k_proj(c_norm)  # [B*C, K, d]

            attn_scores = torch.matmul(q, k.transpose(-1, -2)) / (self.attn_dim ** 0.5)
            attn_weights = F.softmax(attn_scores, dim=-1)   # [B*C, K, K]
            self.last_interaction_matrix = attn_weights.view(B, C, K, K).detach()
            attn_weights = self.dropout(attn_weights)

            # Mix normalized waveforms, rescale back, and add with zero-init gate
            mixed_norm = torch.matmul(attn_weights, c_norm) # [B*C, K, L]
            mixed = mixed_norm * c_std
            c_out = c + self.alpha * mixed
            out = c_out.view(B, C, K, L).permute(0, 3, 1, 2)  # [B, L, C, K]

        return list(out.unbind(dim=-1))


class HorizonWeightedReconstruction(nn.Module):
    """
    Horizon-dependent weighted reconstruction:
    Y_hat[:, :, h] = sum_k (w_{k, h} * Y_hat_k[:, :, h])
    """
    def __init__(self, num_components, pred_len):
        super(HorizonWeightedReconstruction, self).__init__()
        # Shape: [K, 1, 1, pred_len] initialized to 1.0 (starts as exact summation)
        self.weights = nn.Parameter(torch.ones(num_components, 1, 1, pred_len))

    def forward(self, outputs):
        # outputs: list of K tensors, each of shape [Batch, Channel, Pred_Len]
        stacked = torch.stack(outputs, dim=0)  # [K, Batch, Channel, Pred_Len]
        reconstructed = (stacked * self.weights).sum(dim=0)  # [Batch, Channel, Pred_Len]
        return reconstructed


class Model(nn.Module):
    """
    HAWL (Horizon-Aware Wavelet Linear) with modular Decomposition,
    Cross-Scale Interaction, and Reconstruction
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.individual = configs.individual
        self.channels = configs.enc_in

        # 1. Decomposition selection
        self.decomp_type = getattr(configs, 'decomp_type', 'modwt')

        if self.decomp_type == 'moving_avg':
            kernel_size = getattr(configs, 'moving_avg', 25)
            self.decomposition = series_decomp(kernel_size)
            self.num_components = 2
        elif self.decomp_type == 'modwt':
            wavelet_level = getattr(configs, 'wavelet_level', 3)
            self.decomposition = modwt_decomp(level=wavelet_level)
            self.num_components = wavelet_level + 1
        else:
            raise ValueError(f"Unknown decomp_type: {self.decomp_type}")

        # 2. Optional lightweight cross-scale interaction (D1 <-> D2 <-> ... <-> AJ)
        self.cross_scale_type = getattr(configs, 'cross_scale_type', 'none')
        if self.cross_scale_type == 'none':
            self.cross_scale = None
        else:
            self.cross_scale = CrossScaleInteraction(
                num_components=self.num_components,
                seq_len=self.seq_len,
                mode=self.cross_scale_type,
                hidden_mult=getattr(configs, 'cross_scale_hidden_mult', 4),
                attn_dim=getattr(configs, 'cross_scale_attn_dim', 32),
                dropout=getattr(configs, 'cross_scale_dropout', 0.1),
            )

        # 3. Linear projection heads per component
        if self.individual:
            self.Linear_Components = nn.ModuleList([
                nn.ModuleList([nn.Linear(self.seq_len, self.pred_len) for _ in range(self.channels)])
                for _ in range(self.num_components)
            ])
        else:
            self.Linear_Components = nn.ModuleList([
                nn.Linear(self.seq_len, self.pred_len)
                for _ in range(self.num_components)
            ])

        # 4. Reconstruction selection
        self.recon_type = getattr(configs, 'recon_type', 'horizon_weighted')

        if self.recon_type == 'sum':
            self.reconstruction = None
        elif self.recon_type == 'horizon_weighted':
            self.reconstruction = HorizonWeightedReconstruction(self.num_components, self.pred_len)
        else:
            raise ValueError(f"Unknown recon_type: {self.recon_type}")

    def forward(self, x):
        # x: [Batch, Input length, Channel]
        components = self.decomposition(x)

        # Cross-scale interaction before projection
        if self.cross_scale is not None:
            components = self.cross_scale(components)

        outputs = []
        for k, comp in enumerate(components):
            comp = comp.permute(0, 2, 1)  # [Batch, Channel, Seq_Len]
            if self.individual:
                out = torch.zeros(
                    [comp.size(0), comp.size(1), self.pred_len],
                    dtype=comp.dtype,
                    device=comp.device
                )
                for i in range(self.channels):
                    out[:, i, :] = self.Linear_Components[k][i](comp[:, i, :])
            else:
                out = self.Linear_Components[k](comp)
            outputs.append(out)

        # Reconstruction step
        if self.recon_type == 'sum':
            x = torch.stack(outputs, dim=0).sum(dim=0)
        else:
            x = self.reconstruction(outputs)

        return x.permute(0, 2, 1)  # [Batch, Output length, Channel]
