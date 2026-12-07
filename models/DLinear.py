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
    Horizon-dependent weighted reconstruction:
    Y_hat[:, :, h] = sum_k (w_{k, h} * Y_hat_k[:, :, h])
    """
    def __init__(self, num_components, pred_len):
        super(HorizonWeightedReconstruction, self).__init__()
        self.weights = nn.Parameter(torch.ones(num_components, 1, 1, pred_len))

    def forward(self, outputs):
        stacked = torch.stack(outputs, dim=0)  # [K, Batch, Channel, Pred_Len]
        reconstructed = (stacked * self.weights).sum(dim=0)
        return reconstructed


class AdaptiveGatedReconstruction(nn.Module):
    """
    Adaptive gated reconstruction conditioned on the input lookback window X:
    alpha(X) = K * Softmax(W_g X + b_g)
    Y_hat = sum_k (alpha_k(X) * Y_hat_k)
    """
    def __init__(self, seq_len, num_components):
        super(AdaptiveGatedReconstruction, self).__init__()
        self.num_components = num_components
        self.gate = nn.Linear(seq_len, num_components)

        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, outputs, x):
        x_perm = x.permute(0, 2, 1)  # [Batch, Channel, Seq_Len]
        logits = self.gate(x_perm)
        alpha = self.num_components * F.softmax(logits, dim=-1)
        alpha = alpha.permute(2, 0, 1).unsqueeze(-1)  # [K, Batch, Channel, 1]

        stacked = torch.stack(outputs, dim=0)  # [K, Batch, Channel, Pred_Len]
        reconstructed = (stacked * alpha).sum(dim=0)
        return reconstructed


class ResidualCorrectedReconstruction(nn.Module):
    """
    Residual-corrected reconstruction:
    Y_hat = sum_k(Y_hat_k) + f_res(Y_hat_1, ..., Y_hat_K, X)
    """
    def __init__(self, seq_len, pred_len, num_components, hidden_dim=64, dropout=0.1):
        super(ResidualCorrectedReconstruction, self).__init__()
        in_features = seq_len + (num_components * pred_len)
        self.res_net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pred_len)
        )

        nn.init.zeros_(self.res_net[-1].weight)
        nn.init.zeros_(self.res_net[-1].bias)

    def forward(self, outputs, x):
        base_sum = torch.stack(outputs, dim=0).sum(dim=0)  # [Batch, Channel, Pred_Len]

        concat_forecasts = torch.cat(outputs, dim=-1)      # [Batch, Channel, K * Pred_Len]
        x_perm = x.permute(0, 2, 1)                        # [Batch, Channel, Seq_Len]
        res_input = torch.cat([concat_forecasts, x_perm], dim=-1)

        correction = self.res_net(res_input)               # [Batch, Channel, Pred_Len]
        return base_sum + correction


class CovarianceAwareReconstruction(nn.Module):
    """
    Covariance-aware optimal reconstruction (Bates-Granger minimum-variance combination):
    Sigma = L @ L^T + eps * I  (Symmetric Positive-Definite error covariance)
    w* = K * (Sigma^{-1} 1) / (1^T Sigma^{-1} 1)
    Y_hat = sum_k (w*_k * Y_hat_k)
    """
    def __init__(self, num_components, eps=1e-4):
        super(CovarianceAwareReconstruction, self).__init__()
        self.num_components = num_components
        self.eps = eps
        # Lower-triangular Cholesky factor initialized as Identity (starts as exact summation)
        self.L_raw = nn.Parameter(torch.eye(num_components))
        self.register_buffer('ones', torch.ones(num_components, 1))
        self.register_buffer('eye', torch.eye(num_components))

    def get_weights(self):
        # Enforce lower-triangular structure with strictly positive diagonal
        L = torch.tril(self.L_raw)
        diag = F.softplus(torch.diag(self.L_raw)) + self.eps
        L = L - torch.diag(torch.diag(L)) + torch.diag(diag)

        # SPD error covariance matrix: Sigma = L L^T + eps I
        sigma = torch.matmul(L, L.transpose(-1, -2)) + self.eps * self.eye

        # Solve Sigma * u = 1 stably
        u = torch.linalg.solve(sigma, self.ones)  # [K, 1]
        w = self.num_components * u / (torch.matmul(self.ones.t(), u) + self.eps)
        return w  # [K, 1]

    def forward(self, outputs):
        # outputs: list of K tensors, each of shape [Batch, Channel, Pred_Len]
        w = self.get_weights().view(self.num_components, 1, 1, 1)
        stacked = torch.stack(outputs, dim=0)  # [K, Batch, Channel, Pred_Len]
        reconstructed = (stacked * w).sum(dim=0)
        return reconstructed


class Model(nn.Module):
    """
    Decomposition-Linear with modular Decomposition and Reconstruction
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
        self.recon_type = getattr(configs, 'recon_type', 'covariance_aware')

        if self.recon_type == 'sum':
            self.reconstruction = None
        elif self.recon_type == 'horizon_weighted':
            self.reconstruction = HorizonWeightedReconstruction(self.num_components, self.pred_len)
        elif self.recon_type == 'adaptive_gated':
            self.reconstruction = AdaptiveGatedReconstruction(self.seq_len, self.num_components)
        elif self.recon_type == 'residual_corrected':
            res_hidden_dim = getattr(configs, 'res_hidden_dim', 64)
            dropout = getattr(configs, 'dropout', 0.1)
            self.reconstruction = ResidualCorrectedReconstruction(
                self.seq_len, self.pred_len, self.num_components,
                hidden_dim=res_hidden_dim, dropout=dropout
            )
        elif self.recon_type == 'covariance_aware':
            self.reconstruction = CovarianceAwareReconstruction(self.num_components)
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
            out_final = torch.stack(outputs, dim=0).sum(dim=0)
        elif self.recon_type in ('adaptive_gated', 'residual_corrected'):
            out_final = self.reconstruction(outputs, x)
        else:
            out_final = self.reconstruction(outputs)

        return out_final.permute(0, 2, 1)  # [Batch, Output length, Channel]
