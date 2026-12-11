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
    Fixed-filter Causal Haar MODWT.
    Supports any level J (e.g., J in {3, 4, 5, 6, 7}).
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


class AdaptiveMODWTDecomp(nn.Module):
    """
    Adaptive Causal Lossless MODWT supporting:
      1) Learnable wavelet filters (generalized causal Haar / M-tap filters)
      2) Learnable scale-selection across candidate depths J in [min_level, max_level]
         - scale_select_mode='none': standard fixed max_level output
         - scale_select_mode='global': dataset-level learnable depth probabilities
         - scale_select_mode='dynamic': input-conditioned (energy-based) depth probabilities
    Guarantees exact lossless reconstruction: sum(components) == x.
    """
    def __init__(
        self,
        max_level=7,
        min_level=3,
        learnable_wavelet=False,
        wavelet_kernel_size=2,
        scale_select_mode='global',
        temperature=1.0,
    ):
        super(AdaptiveMODWTDecomp, self).__init__()
        assert 1 <= min_level <= max_level, "Must satisfy 1 <= min_level <= max_level"
        assert wavelet_kernel_size >= 2, "wavelet_kernel_size must be >= 2"
        assert scale_select_mode in ('none', 'global', 'dynamic')

        self.max_level = max_level
        self.min_level = min_level
        self.learnable_wavelet = learnable_wavelet
        self.kernel_size = wavelet_kernel_size
        self.scale_select_mode = scale_select_mode
        self.temperature = temperature
        self.num_candidates = max_level - min_level + 1

        # Identity causal tap [0, ..., 0, 1] ensuring g_j + h_j = e_{M-1}
        identity = torch.zeros(wavelet_kernel_size)
        identity[-1] = 1.0
        self.register_buffer('identity_filter', identity)

        if self.learnable_wavelet:
            # Initialize so softmax(low_logits) starts at exact Haar [..., 0.5, 0.5]
            init_logits = torch.full((max_level, wavelet_kernel_size), -10.0)
            init_logits[:, -2:] = 0.0
            self.low_logits = nn.Parameter(init_logits)
        else:
            self.register_buffer('low_filter', torch.tensor([0.5, 0.5]).view(1, 1, 2))
            self.register_buffer('high_filter', torch.tensor([-0.5, 0.5]).view(1, 1, 2))

        if self.scale_select_mode == 'global':
            self.depth_logits = nn.Parameter(torch.zeros(self.num_candidates))
        elif self.scale_select_mode == 'dynamic':
            # Lightweight energy-to-depth gate operating per channel
            self.scale_gate = nn.Sequential(
                nn.Linear(max_level + 1, max_level + 1),
                nn.GELU(),
                nn.Linear(max_level + 1, self.num_candidates),
            )
            # Zero-init final layer so initial depth distribution is uniform
            nn.init.zeros_(self.scale_gate[-1].weight)
            nn.init.zeros_(self.scale_gate[-1].bias)

    def _get_level_filters(self, j, C):
        if self.learnable_wavelet:
            low_1d = F.softmax(self.low_logits[j], dim=-1)          # [M]
            high_1d = self.identity_filter - low_1d                 # [M]
            low_w = low_1d.view(1, 1, self.kernel_size).expand(C, 1, self.kernel_size)
            high_w = high_1d.view(1, 1, self.kernel_size).expand(C, 1, self.kernel_size)
            k_size = self.kernel_size
        else:
            low_w = self.low_filter.expand(C, 1, 2)
            high_w = self.high_filter.expand(C, 1, 2)
            k_size = 2
        return low_w, high_w, k_size

    def get_depth_probabilities(self):
        """Helper to inspect learned global depth distribution for analysis/plots."""
        if self.scale_select_mode != 'global':
            return None
        return F.softmax(self.depth_logits / self.temperature, dim=0).detach()

    def forward(self, x):
        # x: [B, L, C]
        B, L, C = x.shape
        v = x.permute(0, 2, 1)  # [B, C, L]

        details = []
        approx_list = []

        for j in range(self.max_level):
            dilation = 2 ** j
            low_w, high_w, k_size = self._get_level_filters(j, C)
            pad_left = (k_size - 1) * dilation
            v_padded = F.pad(v, (pad_left, 0), mode='replicate')

            w_j = F.conv1d(v_padded, high_w, dilation=dilation, groups=C)
            v_j = F.conv1d(v_padded, low_w, dilation=dilation, groups=C)

            details.append(w_j.permute(0, 2, 1))       # [B, L, C]
            approx_list.append(v_j.permute(0, 2, 1))   # [B, L, C]
            v = v_j

        if self.scale_select_mode == 'none':
            return details + [approx_list[-1]]

        # Compute depth probabilities over J in [min_level, ..., max_level]
        if self.scale_select_mode == 'global':
            # Shape: [1, 1, 1, num_candidates]
            probs = F.softmax(self.depth_logits / self.temperature, dim=0).view(1, 1, 1, -1)
        else:
            # Dynamic per-window, per-channel spectral energy descriptors: [B, C, max_level + 1]
            band_stack = torch.stack(details + [approx_list[-1]], dim=-1)  # [B, L, C, K]
            band_energy = band_stack.abs().mean(dim=1)                     # [B, C, K]
            logits = self.scale_gate(band_energy) / self.temperature       # [B, C, num_candidates]
            probs = F.softmax(logits, dim=-1).unsqueeze(1)                 # [B, 1, C, num_candidates]

        # Survival weights S_j = sum_{m >= j} pi_m for j in [min_level, max_level]
        tail_probs = torch.flip(
            torch.cumsum(torch.flip(probs, dims=[-1]), dim=-1),
            dims=[-1]
        )

        # Gate details beyond min_level while keeping exact lossless sum
        components = []
        for j in range(1, self.max_level + 1):
            d_j = details[j - 1]
            if j > self.min_level:
                s_j = tail_probs[..., j - self.min_level]  # [1/B, 1, 1/C]
                d_j = d_j * s_j
            components.append(d_j)

        # Adaptive approximation: A_adapt = sum_{m=min_level}^{max_level} pi_m * A_m
        cand_approx = torch.stack(approx_list[self.min_level - 1:], dim=-1)  # [B, L, C, num_candidates]
        a_adaptive = (cand_approx * probs).sum(dim=-1)                       # [B, L, C]
        components.append(a_adaptive)

        return components


class HorizonWeightedReconstruction(nn.Module):
    """
    Horizon-dependent weighted reconstruction:
    Y_hat[:, :, h] = sum_k (w_{k, h} * Y_hat_k[:, :, h])
    """
    def __init__(self, num_components, pred_len):
        super(HorizonWeightedReconstruction, self).__init__()
        self.weights = nn.Parameter(torch.ones(num_components, 1, 1, pred_len))

    def forward(self, outputs):
        stacked = torch.stack(outputs, dim=0)  # [K, Batch, Channel, Pred_Len]
        reconstructed = (stacked * self.weights).sum(dim=0)  # [Batch, Channel, Pred_Len]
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
        elif self.decomp_type == 'import torch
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
    Fixed-filter Causal Haar MODWT.
    Supports any level J (e.g., J in {3, 4, 5, 6, 7}).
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


class AdaptiveMODWTDecomp(nn.Module):
    """
    Adaptive Causal Lossless MODWT supporting:
      1) Learnable wavelet filters (generalized causal Haar / M-tap filters)
      2) Learnable scale-selection across candidate depths J in [min_level, max_level]
         - scale_select_mode='none': standard fixed max_level output
         - scale_select_mode='global': dataset-level learnable depth probabilities
         - scale_select_mode='dynamic': input-conditioned (energy-based) depth probabilities
    Guarantees exact lossless reconstruction: sum(components) == x.
    """
    def __init__(
        self,
        max_level=7,
        min_level=3,
        learnable_wavelet=False,
        wavelet_kernel_size=2,
        scale_select_mode='global',
        temperature=1.0,
    ):
        super(AdaptiveMODWTDecomp, self).__init__()
        assert 1 <= min_level <= max_level, "Must satisfy 1 <= min_level <= max_level"
        assert wavelet_kernel_size >= 2, "wavelet_kernel_size must be >= 2"
        assert scale_select_mode in ('none', 'global', 'dynamic')

        self.max_level = max_level
        self.min_level = min_level
        self.learnable_wavelet = learnable_wavelet
        self.kernel_size = wavelet_kernel_size
        self.scale_select_mode = scale_select_mode
        self.temperature = temperature
        self.num_candidates = max_level - min_level + 1

        # Identity causal tap [0, ..., 0, 1] ensuring g_j + h_j = e_{M-1}
        identity = torch.zeros(wavelet_kernel_size)
        identity[-1] = 1.0
        self.register_buffer('identity_filter', identity)

        if self.learnable_wavelet:
            # Initialize so softmax(low_logits) starts at exact Haar [..., 0.5, 0.5]
            init_logits = torch.full((max_level, wavelet_kernel_size), -10.0)
            init_logits[:, -2:] = 0.0
            self.low_logits = nn.Parameter(init_logits)
        else:
            self.register_buffer('low_filter', torch.tensor([0.5, 0.5]).view(1, 1, 2))
            self.register_buffer('high_filter', torch.tensor([-0.5, 0.5]).view(1, 1, 2))

        if self.scale_select_mode == 'global':
            self.depth_logits = nn.Parameter(torch.zeros(self.num_candidates))
        elif self.scale_select_mode == 'dynamic':
            # Lightweight energy-to-depth gate operating per channel
            self.scale_gate = nn.Sequential(
                nn.Linear(max_level + 1, max_level + 1),
                nn.GELU(),
                nn.Linear(max_level + 1, self.num_candidates),
            )
            # Zero-init final layer so initial depth distribution is uniform
            nn.init.zeros_(self.scale_gate[-1].weight)
            nn.init.zeros_(self.scale_gate[-1].bias)

    def _get_level_filters(self, j, C):
        if self.learnable_wavelet:
            low_1d = F.softmax(self.low_logits[j], dim=-1)          # [M]
            high_1d = self.identity_filter - low_1d                 # [M]
            low_w = low_1d.view(1, 1, self.kernel_size).expand(C, 1, self.kernel_size)
            high_w = high_1d.view(1, 1, self.kernel_size).expand(C, 1, self.kernel_size)
            k_size = self.kernel_size
        else:
            low_w = self.low_filter.expand(C, 1, 2)
            high_w = self.high_filter.expand(C, 1, 2)
            k_size = 2
        return low_w, high_w, k_size

    def get_depth_probabilities(self):
        """Helper to inspect learned global depth distribution for analysis/plots."""
        if self.scale_select_mode != 'global':
            return None
        return F.softmax(self.depth_logits / self.temperature, dim=0).detach()

    def forward(self, x):
        # x: [B, L, C]
        B, L, C = x.shape
        v = x.permute(0, 2, 1)  # [B, C, L]

        details = []
        approx_list = []

        for j in range(self.max_level):
            dilation = 2 ** j
            low_w, high_w, k_size = self._get_level_filters(j, C)
            pad_left = (k_size - 1) * dilation
            v_padded = F.pad(v, (pad_left, 0), mode='replicate')

            w_j = F.conv1d(v_padded, high_w, dilation=dilation, groups=C)
            v_j = F.conv1d(v_padded, low_w, dilation=dilation, groups=C)

            details.append(w_j.permute(0, 2, 1))       # [B, L, C]
            approx_list.append(v_j.permute(0, 2, 1))   # [B, L, C]
            v = v_j

        if self.scale_select_mode == 'none':
            return details + [approx_list[-1]]

        # Compute depth probabilities over J in [min_level, ..., max_level]
        if self.scale_select_mode == 'global':
            # Shape: [1, 1, 1, num_candidates]
            probs = F.softmax(self.depth_logits / self.temperature, dim=0).view(1, 1, 1, -1)
        else:
            # Dynamic per-window, per-channel spectral energy descriptors: [B, C, max_level + 1]
            band_stack = torch.stack(details + [approx_list[-1]], dim=-1)  # [B, L, C, K]
            band_energy = band_stack.abs().mean(dim=1)                     # [B, C, K]
            logits = self.scale_gate(band_energy) / self.temperature       # [B, C, num_candidates]
            probs = F.softmax(logits, dim=-1).unsqueeze(1)                 # [B, 1, C, num_candidates]

        # Survival weights S_j = sum_{m >= j} pi_m for j in [min_level, max_level]
        tail_probs = torch.flip(
            torch.cumsum(torch.flip(probs, dims=[-1]), dim=-1),
            dims=[-1]
        )

        # Gate details beyond min_level while keeping exact lossless sum
        components = []
        for j in range(1, self.max_level + 1):
            d_j = details[j - 1]
            if j > self.min_level:
                s_j = tail_probs[..., j - self.min_level]  # [1/B, 1, 1/C]
                d_j = d_j * s_j
            components.append(d_j)

        # Adaptive approximation: A_adapt = sum_{m=min_level}^{max_level} pi_m * A_m
        cand_approx = torch.stack(approx_list[self.min_level - 1:], dim=-1)  # [B, L, C, num_candidates]
        a_adaptive = (cand_approx * probs).sum(dim=-1)                       # [B, L, C]
        components.append(a_adaptive)

        return components


class HorizonWeightedReconstruction(nn.Module):
    """
    Horizon-dependent weighted reconstruction:
    Y_hat[:, :, h] = sum_k (w_{k, h} * Y_hat_k[:, :, h])
    """
    def __init__(self, num_components, pred_len):
        super(HorizonWeightedReconstruction, self).__init__()
        self.weights = nn.Parameter(torch.ones(num_components, 1, 1, pred_len))

    def forward(self, outputs):
        stacked = torch.stack(outputs, dim=0)  # [K, Batch, Channel, Pred_Len]
        reconstructed = (stacked * self.weights).sum(dim=0)  # [Batch, Channel, Pred_Len]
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
        elif self.decomp_type == 'adaptive_modwt':
            max_level = getattr(configs, 'wavelet_level', 7)
            min_level = getattr(configs, 'min_wavelet_level', 3)
            learnable_wavelet = getattr(configs, 'learnable_wavelet', False)
            wavelet_kernel_size = getattr(configs, 'wavelet_kernel_size', 2)
            scale_select_mode = getattr(configs, 'scale_select_mode', 'global')
            temperature = getattr(configs, 'scale_temperature', 1.0)

            self.decomposition = AdaptiveMODWTDecomp(
                max_level=max_level,
                min_level=min_level,
                learnable_wavelet=learnable_wavelet,
                wavelet_kernel_size=wavelet_kernel_size,
                scale_select_mode=scale_select_mode,
                temperature=temperature,
            )
            self.num_components = max_level + 1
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

        return x.permute(0, 2, 1)  # [Batch, Output length, Channel]import torch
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
    Fixed-filter Causal Haar MODWT.
    Supports any level J (e.g., J in {3, 4, 5, 6, 7}).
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


class AdaptiveMODWTDecomp(nn.Module):
    """
    Adaptive Causal Lossless MODWT supporting:
      1) Learnable wavelet filters (generalized causal Haar / M-tap filters)
      2) Learnable scale-selection across candidate depths J in [min_level, max_level]
         - scale_select_mode='none': standard fixed max_level output
         - scale_select_mode='global': dataset-level learnable depth probabilities
         - scale_select_mode='dynamic': input-conditioned (energy-based) depth probabilities
    Guarantees exact lossless reconstruction: sum(components) == x.
    """
    def __init__(
        self,
        max_level=7,
        min_level=3,
        learnable_wavelet=False,
        wavelet_kernel_size=2,
        scale_select_mode='global',
        temperature=1.0,
    ):
        super(AdaptiveMODWTDecomp, self).__init__()
        assert 1 <= min_level <= max_level, "Must satisfy 1 <= min_level <= max_level"
        assert wavelet_kernel_size >= 2, "wavelet_kernel_size must be >= 2"
        assert scale_select_mode in ('none', 'global', 'dynamic')

        self.max_level = max_level
        self.min_level = min_level
        self.learnable_wavelet = learnable_wavelet
        self.kernel_size = wavelet_kernel_size
        self.scale_select_mode = scale_select_mode
        self.temperature = temperature
        self.num_candidates = max_level - min_level + 1

        # Identity causal tap [0, ..., 0, 1] ensuring g_j + h_j = e_{M-1}
        identity = torch.zeros(wavelet_kernel_size)
        identity[-1] = 1.0
        self.register_buffer('identity_filter', identity)

        if self.learnable_wavelet:
            # Initialize so softmax(low_logits) starts at exact Haar [..., 0.5, 0.5]
            init_logits = torch.full((max_level, wavelet_kernel_size), -10.0)
            init_logits[:, -2:] = 0.0
            self.low_logits = nn.Parameter(init_logits)
        else:
            self.register_buffer('low_filter', torch.tensor([0.5, 0.5]).view(1, 1, 2))
            self.register_buffer('high_filter', torch.tensor([-0.5, 0.5]).view(1, 1, 2))

        if self.scale_select_mode == 'global':
            self.depth_logits = nn.Parameter(torch.zeros(self.num_candidates))
        elif self.scale_select_mode == 'dynamic':
            # Lightweight energy-to-depth gate operating per channel
            self.scale_gate = nn.Sequential(
                nn.Linear(max_level + 1, max_level + 1),
                nn.GELU(),
                nn.Linear(max_level + 1, self.num_candidates),
            )
            # Zero-init final layer so initial depth distribution is uniform
            nn.init.zeros_(self.scale_gate[-1].weight)
            nn.init.zeros_(self.scale_gate[-1].bias)

    def _get_level_filters(self, j, C):
        if self.learnable_wavelet:
            low_1d = F.softmax(self.low_logits[j], dim=-1)          # [M]
            high_1d = self.identity_filter - low_1d                 # [M]
            low_w = low_1d.view(1, 1, self.kernel_size).expand(C, 1, self.kernel_size)
            high_w = high_1d.view(1, 1, self.kernel_size).expand(C, 1, self.kernel_size)
            k_size = self.kernel_size
        else:
            low_w = self.low_filter.expand(C, 1, 2)
            high_w = self.high_filter.expand(C, 1, 2)
            k_size = 2
        return low_w, high_w, k_size

    def get_depth_probabilities(self):
        """Helper to inspect learned global depth distribution for analysis/plots."""
        if self.scale_select_mode != 'global':
            return None
        return F.softmax(self.depth_logits / self.temperature, dim=0).detach()

    def forward(self, x):
        # x: [B, L, C]
        B, L, C = x.shape
        v = x.permute(0, 2, 1)  # [B, C, L]

        details = []
        approx_list = []

        for j in range(self.max_level):
            dilation = 2 ** j
            low_w, high_w, k_size = self._get_level_filters(j, C)
            pad_left = (k_size - 1) * dilation
            v_padded = F.pad(v, (pad_left, 0), mode='replicate')

            w_j = F.conv1d(v_padded, high_w, dilation=dilation, groups=C)
            v_j = F.conv1d(v_padded, low_w, dilation=dilation, groups=C)

            details.append(w_j.permute(0, 2, 1))       # [B, L, C]
            approx_list.append(v_j.permute(0, 2, 1))   # [B, L, C]
            v = v_j

        if self.scale_select_mode == 'none':
            return details + [approx_list[-1]]

        # Compute depth probabilities over J in [min_level, ..., max_level]
        if self.scale_select_mode == 'global':
            # Shape: [1, 1, 1, num_candidates]
            probs = F.softmax(self.depth_logits / self.temperature, dim=0).view(1, 1, 1, -1)
        else:
            # Dynamic per-window, per-channel spectral energy descriptors: [B, C, max_level + 1]
            band_stack = torch.stack(details + [approx_list[-1]], dim=-1)  # [B, L, C, K]
            band_energy = band_stack.abs().mean(dim=1)                     # [B, C, K]
            logits = self.scale_gate(band_energy) / self.temperature       # [B, C, num_candidates]
            probs = F.softmax(logits, dim=-1).unsqueeze(1)                 # [B, 1, C, num_candidates]

        # Survival weights S_j = sum_{m >= j} pi_m for j in [min_level, max_level]
        tail_probs = torch.flip(
            torch.cumsum(torch.flip(probs, dims=[-1]), dim=-1),
            dims=[-1]
        )

        # Gate details beyond min_level while keeping exact lossless sum
        components = []
        for j in range(1, self.max_level + 1):
            d_j = details[j - 1]
            if j > self.min_level:
                s_j = tail_probs[..., j - self.min_level]  # [1/B, 1, 1/C]
                d_j = d_j * s_j
            components.append(d_j)

        # Adaptive approximation: A_adapt = sum_{m=min_level}^{max_level} pi_m * A_m
        cand_approx = torch.stack(approx_list[self.min_level - 1:], dim=-1)  # [B, L, C, num_candidates]
        a_adaptive = (cand_approx * probs).sum(dim=-1)                       # [B, L, C]
        components.append(a_adaptive)

        return components


class HorizonWeightedReconstruction(nn.Module):
    """
    Horizon-dependent weighted reconstruction:
    Y_hat[:, :, h] = sum_k (w_{k, h} * Y_hat_k[:, :, h])
    """
    def __init__(self, num_components, pred_len):
        super(HorizonWeightedReconstruction, self).__init__()
        self.weights = nn.Parameter(torch.ones(num_components, 1, 1, pred_len))

    def forward(self, outputs):
        stacked = torch.stack(outputs, dim=0)  # [K, Batch, Channel, Pred_Len]
        reconstructed = (stacked * self.weights).sum(dim=0)  # [Batch, Channel, Pred_Len]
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
        self.decomp_type = getattr(configs, 'decomp_type', 'adaptive_modwt')

        if self.decomp_type == 'moving_avg':
            kernel_size = getattr(configs, 'moving_avg', 25)
            self.decomposition = series_decomp(kernel_size)
            self.num_components = 2
        elif self.decomp_type == 'modwt':
            wavelet_level = getattr(configs, 'wavelet_level', 3)
            self.decomposition = modwt_decomp(level=wavelet_level)
            self.num_components = wavelet_level + 1
        elif self.decomp_type == 'adaptive_modwt':
            max_level = getattr(configs, 'wavelet_level', 7)
            min_level = getattr(configs, 'min_wavelet_level', 3)
            learnable_wavelet = getattr(configs, 'learnable_wavelet', False)
            wavelet_kernel_size = getattr(configs, 'wavelet_kernel_size', 2)
            scale_select_mode = getattr(configs, 'scale_select_mode', 'global')
            temperature = getattr(configs, 'scale_temperature', 1.0)

            self.decomposition = AdaptiveMODWTDecomp(
                max_level=max_level,
                min_level=min_level,
                learnable_wavelet=learnable_wavelet,
                wavelet_kernel_size=wavelet_kernel_size,
                scale_select_mode=scale_select_mode,
                temperature=temperature,
            )
            self.num_components = max_level + 1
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

        return x.permute(0, 2, 1)  # [Batch, Output length, Channel]':
            max_level = getattr(configs, 'wavelet_level', 7)
            min_level = getattr(configs, 'min_wavelet_level', 3)
            learnable_wavelet = getattr(configs, 'learnable_wavelet', False)
            wavelet_kernel_size = getattr(configs, 'wavelet_kernel_size', 2)
            scale_select_mode = getattr(configs, 'scale_select_mode', 'global')
            temperature = getattr(configs, 'scale_temperature', 1.0)

            self.decomposition = AdaptiveMODWTDecomp(
                max_level=max_level,
                min_level=min_level,
                learnable_wavelet=learnable_wavelet,
                wavelet_kernel_size=wavelet_kernel_size,
                scale_select_mode=scale_select_mode,
                temperature=temperature,
            )
            self.num_components = max_level + 1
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
