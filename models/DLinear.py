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
    Each component has the exact same shape as input: [Batch, Seq_Len, Channel]
    """
    def __init__(self, level=3):
        super(modwt_decomp, self).__init__()
        self.level = level
        # Haar MODWT filters: low_pass + high_pass = exact identity at current step
        self.register_buffer('low_filter', torch.tensor([0.5, 0.5]).view(1, 1, 2))
        self.register_buffer('high_filter', torch.tensor([-0.5, 0.5]).view(1, 1, 2))

    def forward(self, x):
        # x: [Batch, Seq_Len, Channel] -> [Batch, Channel, Seq_Len]
        B, L, C = x.shape
        v = x.permute(0, 2, 1)
        components = []

        # Expand filters for depthwise convolution across all channels
        low_w = self.low_filter.expand(C, 1, 2)
        high_w = self.high_filter.expand(C, 1, 2)

        for j in range(self.level):
            dilation = 2 ** j
            # Causal left padding to preserve exact sequence length L
            v_padded = F.pad(v, (dilation, 0), mode='replicate')

            # Detail (high-frequency) and Approximation (low-frequency)
            w_j = F.conv1d(v_padded, high_w, dilation=dilation, groups=C)
            v_j = F.conv1d(v_padded, low_w, dilation=dilation, groups=C)

            components.append(w_j.permute(0, 2, 1))  # [Batch, Seq_Len, Channel]
            v = v_j

        # Add the final approximation (lowest frequency / trend)
        components.append(v.permute(0, 2, 1))
        return components


class Model(nn.Module):
    """
    Decomposition-Linear with modular decomposition (MovingAvg / MODWT)
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.individual = configs.individual
        self.channels = configs.enc_in

        # Choose decomposition type from configs (default: 'modwt')
        self.decomp_type = getattr(configs, 'decomp_type', 'modwt')

        if self.decomp_type == 'moving_avg':
            kernel_size = getattr(configs, 'moving_avg', 25)
            self.decomposition = series_decomp(kernel_size)
            self.num_components = 2
        elif self.decomp_type == 'modwt':
            wavelet_level = getattr(configs, 'wavelet_level', 4)
            self.decomposition = modwt_decomp(level=wavelet_level)
            self.num_components = wavelet_level + 1  # J details + 1 approximation
        else:
            raise ValueError(f"Unknown decomp_type: {self.decomp_type}")

        # One linear projection head per decomposed component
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

    def forward(self, x):
        # x: [Batch, Input length, Channel]
        components = self.decomposition(x)  # List of K tensors: [Batch, Seq_Len, Channel]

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

        # Simple summation reconstruction (Baseline)
        x = torch.stack(outputs, dim=0).sum(dim=0)
        return x.permute(0, 2, 1)  # [Batch, Output length, Channel]
