import math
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


class HorizonWeightedReconstruction(nn.Module):
    """
    Static horizon-dependent weighted reconstruction (previous baseline):
    Y_hat[:, :, h] = sum_k (w_{k, h} * Y_hat_k[:, :, h])
    """
    def __init__(self, num_components, pred_len):
        super(HorizonWeightedReconstruction, self).__init__()
        self.weights = nn.Parameter(torch.ones(num_components, 1, 1, pred_len))

    def forward(self, outputs, components=None):
        # outputs: list of K tensors, each of shape [Batch, Channel, Pred_Len]
        stacked = torch.stack(outputs, dim=0)  # [K, Batch, Channel, Pred_Len]
        reconstructed = (stacked * self.weights).sum(dim=0)  # [Batch, Channel, Pred_Len]
        return reconstructed


class HorizonDependentGatingModule(nn.Module):
    """
    Input-Conditioned Horizon-Dependent Gating Module.
    Dynamically generates per-window, per-channel, per-horizon component weights
    Gamma(X) of shape [B, C, K, H] conditioned on multi-scale input statistics.
    """
    def __init__(
        self,
        num_components,
        pred_len,
        hidden_dim=32,
        horizon_rank=8,
        gate_mode='sigmoid',
        dropout=0.1,
    ):
        super(HorizonDependentGatingModule, self).__init__()
        assert gate_mode in ('sigmoid', 'softmax'), "gate_mode must be 'sigmoid' or 'softmax'"

        self.num_components = num_components
        self.pred_len = pred_len
        self.horizon_rank = min(horizon_rank, pred_len)
        self.gate_mode = gate_mode

        # 3 shift-invariant descriptors per wavelet component:
        # [global_std, recent_std, local_drift]
        in_dim = 3 * num_components

        self.context_net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_components * self.horizon_rank),
        )

        # Zero-init final projection so gates start at exact 1.0 (unweighted MODWT sum)
        nn.init.zeros_(self.context_net[-1].weight)
        nn.init.zeros_(self.context_net[-1].bias)

        # Learnable smooth horizon basis initialized with cosine modes over t in [0, 1]
        t = torch.linspace(0.0, 1.0, pred_len)
        cos_basis = torch.stack(
            [torch.cos(r * math.pi * t) for r in range(self.horizon_rank)], dim=0
        )  # [R, H]
        self.horizon_basis = nn.Parameter(cos_basis)

        # Optional static horizon prior bias (starts at 0.0 -> gate = 1.0)
        self.static_logits = nn.Parameter(torch.zeros(1, 1, num_components, pred_len))

    def _extract_input_descriptors(self, components):
        # components: list of K tensors, each [B, L, C]
        # Stack to [B, C, K, L]
        comp_stack = torch.stack(components, dim=2).permute(0, 3, 2, 1)
        L = comp_stack.size(-1)
        q = max(1, L // 4)

        global_std = comp_stack.std(dim=-1, unbiased=False)                          # [B, C, K]
        recent_std = comp_stack[..., -q:].std(dim=-1, unbiased=False)                # [B, C, K]
        local_drift = comp_stack[..., -q:].mean(dim=-1) - comp_stack[..., :q].mean(dim=-1)  # [B, C, K]

        feats = torch.cat([global_std, recent_std, local_drift], dim=-1)             # [B, C, 3*K]
        return feats

    def compute_gates(self, components):
        """
        Computes dynamic gates Gamma(X) of shape [B, C, K, H].
        Can also be called directly during evaluation to visualize learned gates.
        """
        feats = self._extract_input_descriptors(components)                          # [B, C, 3*K]
        B, C, _ = feats.shape

        # Dynamic basis coefficients: [B, C, K, R]
        coeffs = self.context_net(feats).view(B, C, self.num_components, self.horizon_rank)

        # Project to horizon axis: [B, C, K, H]
        dynamic_logits = torch.einsum('bckr,rh->bckh', coeffs, self.horizon_basis)
        logits = self.static_logits + dynamic_logits

        if self.gate_mode == 'sigmoid':
            # Bounded in (0, 2), exact 1.0 at initialization
            gates = 2.0 * torch.sigmoid(logits)
        else:
            # Competitive weighting across K components, mean = 1.0 at initialization
            gates = self.num_components * F.softmax(logits, dim=2)

        return gates

    def forward(self, outputs, components):
        # outputs: list of K tensors, each [B, C, H]
        gates = self.compute_gates(components)                                       # [B, C, K, H]
        stacked_out = torch.stack(outputs, dim=2)                                    # [B, C, K, H]
        reconstructed = (stacked_out * gates).sum(dim=2)                             # [B, C, H]
        return reconstructed


class Model(nn.Module):
    """
    HAWL (Horizon-Aware Wavelet Linear) with modular Decomposition and Reconstruction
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

        # 2. Linear projection heads per component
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

        # 3. Reconstruction selection
        self.recon_type = getattr(configs, 'recon_type', 'input_gated')

        if self.recon_type == 'sum':
            self.reconstruction = None
        elif self.recon_type == 'horizon_weighted':
            self.reconstruction = HorizonWeightedReconstruction(self.num_components, self.pred_len)
        elif self.recon_type == 'input_gated':
            gate_hidden = getattr(configs, 'gate_hidden_dim', 32)
            gate_rank = getattr(configs, 'gate_horizon_rank', 8)
            gate_mode = getattr(configs, 'gate_mode', 'sigmoid')
            gate_dropout = getattr(configs, 'gate_dropout', 0.1)
            self.reconstruction = HorizonDependentGatingModule(
                num_components=self.num_components,
                pred_len=self.pred_len,
                hidden_dim=gate_hidden,
                horizon_rank=gate_rank,
                gate_mode=gate_mode,
                dropout=gate_dropout,
            )
        else:
            raise ValueError(f"Unknown recon_type: {self.recon_type}")

    def forward(self, x):
        # x: [Batch, Input length, Channel]
        components = self.decomposition(x)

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
        elif self.recon_type == 'horizon_weighted':
            x = self.reconstruction(outputs)
        else:
            x = self.reconstruction(outputs, components)

        return x.permute(0, 2, 1)  # [Batch, Output length, Channel]
