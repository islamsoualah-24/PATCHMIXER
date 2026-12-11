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


class SharedLowRankHorizonProjection(nn.Module):
    """
    Shared Low-Rank Horizon Projection for multi-scale components.
    Modes:
      - share_encoder=False ('shared_low_rank'):
          Band-specific temporal encoders A_k (L -> r) + Shared horizon basis U (r -> H).
          Each band projects into a shared r-dim horizon subspace, making subsequent
          horizon-dependent weighting Gamma mathematically non-redundant for r < H.
      - share_encoder=True ('fully_shared_low_rank'):
          Both temporal encoder V (L -> r) and horizon basis U (r -> H) are shared across bands.
    """
    def __init__(
        self,
        num_components,
        seq_len,
        pred_len,
        rank=32,
        individual=False,
        channels=1,
        share_encoder=False,
        dropout=0.0,
    ):
        super(SharedLowRankHorizonProjection, self).__init__()
        assert rank > 0, "low_rank must be a positive integer"

        self.num_components = num_components
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.rank = rank
        self.individual = individual
        self.channels = channels
        self.share_encoder = share_encoder
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if self.individual:
            # Shared horizon decoder U per channel across all K wavelet components
            self.shared_horizon = nn.ModuleList([
                nn.Linear(rank, pred_len, bias=True) for _ in range(channels)
            ])
            if self.share_encoder:
                self.shared_encoder = nn.ModuleList([
                    nn.Linear(seq_len, rank, bias=False) for _ in range(channels)
                ])
            else:
                self.encoders = nn.ModuleList([
                    nn.ModuleList([nn.Linear(seq_len, rank, bias=False) for _ in range(channels)])
                    for _ in range(num_components)
                ])
        else:
            # Channel-shared, component-shared horizon decoder U: [r -> H]
            self.shared_horizon = nn.Linear(rank, pred_len, bias=True)
            if self.share_encoder:
                self.shared_encoder = nn.Linear(seq_len, rank, bias=False)
            else:
                self.encoders = nn.ModuleList([
                    nn.Linear(seq_len, rank, bias=False) for _ in range(num_components)
                ])

    def forward(self, components):
        """
        Args:
            components: list of K tensors, each of shape [B, L, C]
        Returns:
            outputs: list of K tensors, each of shape [B, C, H]
        """
        outputs = []
        for k, comp in enumerate(components):
            comp_t = comp.permute(0, 2, 1)  # [B, C, L]
            if self.individual:
                out = torch.zeros(
                    [comp_t.size(0), comp_t.size(1), self.pred_len],
                    dtype=comp_t.dtype,
                    device=comp_t.device
                )
                for i in range(self.channels):
                    enc = self.shared_encoder[i] if self.share_encoder else self.encoders[k][i]
                    z_i = self.dropout(enc(comp_t[:, i, :]))       # [B, r]
                    out[:, i, :] = self.shared_horizon[i](z_i)     # [B, H]
            else:
                enc = self.shared_encoder if self.share_encoder else self.encoders[k]
                z = self.dropout(enc(comp_t))                      # [B, C, r]
                out = self.shared_horizon(z)                       # [B, C, H]
            outputs.append(out)
        return outputs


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
    HAWL (Horizon-Aware Wavelet Linear) with modular Decomposition, Projection, and Reconstruction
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

        # 2. Projection selection ('independent', 'shared_low_rank', 'fully_shared_low_rank')
        self.proj_type = getattr(configs, 'proj_type', 'shared_low_rank')

        if self.proj_type == 'independent':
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
        elif self.proj_type in ('shared_low_rank', 'fully_shared_low_rank'):
            low_rank = getattr(configs, 'low_rank', 32)
            proj_dropout = getattr(configs, 'proj_dropout', 0.0)
            self.projection = SharedLowRankHorizonProjection(
                num_components=self.num_components,
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                rank=low_rank,
                individual=self.individual,
                channels=self.channels,
                share_encoder=(self.proj_type == 'fully_shared_low_rank'),
                dropout=proj_dropout,
            )
        else:
            raise ValueError(f"Unknown proj_type: {self.proj_type}")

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

        # Projection step
        if self.proj_type == 'independent':
            outputs = []
            for k, comp in enumerate(components):
                comp_t = comp.permute(0, 2, 1)  # [Batch, Channel, Seq_Len]
                if self.individual:
                    out = torch.zeros(
                        [comp_t.size(0), comp_t.size(1), self.pred_len],
                        dtype=comp_t.dtype,
                        device=comp_t.device
                    )
                    for i in range(self.channels):
                        out[:, i, :] = self.Linear_Components[k][i](comp_t[:, i, :])
                else:
                    out = self.Linear_Components[k](comp_t)
                outputs.append(out)
        else:
            outputs = self.projection(components)

        # Reconstruction step
        if self.recon_type == 'sum':
            x = torch.stack(outputs, dim=0).sum(dim=0)
        else:
            x = self.reconstruction(outputs)

        return x.permute(0, 2, 1)  # [Batch, Output length, Channel]
