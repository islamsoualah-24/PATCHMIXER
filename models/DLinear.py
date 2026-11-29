import torch
import torch.nn as nn
import torch.fft

# ==========================================
# 1. مكون التردد المركب مع مرشّح الترددات (ComplexFreqLinear + Low-Pass Filter)
# ==========================================
class ComplexFreqLinear(nn.Module):
    def __init__(self, seq_len, pred_len, enc_in, individual=False, cut_freq=0.5):
        super(ComplexFreqLinear, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.total_len = seq_len + pred_len
        self.individual = individual
        self.channels = enc_in

        max_freq = seq_len // 2 + 1

        # دعم cut_freq كنسبة مئوية (0 < cut_freq <= 1.0) أو كعدد صحيح للترددات
        if isinstance(cut_freq, float) and 0.0 < cut_freq <= 1.0:
            self.dominance_freq = max(1, int(max_freq * cut_freq))
        else:
            self.dominance_freq = min(max(1, int(cut_freq)), max_freq)

        self.length_ratio = self.total_len / self.seq_len
        self.out_upsample_dim = int(self.dominance_freq * self.length_ratio)

        if self.individual:
            self.freq_upsampler = nn.ModuleList([
                nn.Linear(self.dominance_freq, self.out_upsample_dim).to(torch.cfloat)
                for _ in range(self.channels)
            ])
        else:
            self.freq_upsampler = nn.Linear(
                self.dominance_freq, self.out_upsample_dim
            ).to(torch.cfloat)

    def forward(self, x):
        # x shape: [Batch, channels, seq_len]

        # 1. تحويل فورييه السريع
        low_specx = torch.fft.rfft(x, dim=-1)

        # 2. الاحتفاظ بالنسبة المحددة من الترددات المنخفضة (Low-Pass Filter)
        low_specx = low_specx[:, :, :self.dominance_freq]

        # 3. الإسقاط الخطي المركب
        if self.individual:
            low_specxy_ = torch.zeros(
                [low_specx.size(0), self.channels, self.out_upsample_dim],
                dtype=low_specx.dtype, device=low_specx.device
            )
            for i in range(self.channels):
                low_specxy_[:, i, :] = self.freq_upsampler[i](low_specx[:, i, :])
        else:
            low_specxy_ = self.freq_upsampler(low_specx)

        # 4. حشو الترددات العالية بالأصفار (Zero-Padding) لتطابق الطول الكلي
        out_freq_dim = self.total_len // 2 + 1
        low_specxy = torch.zeros(
            [low_specxy_.size(0), low_specxy_.size(1), out_freq_dim],
            dtype=low_specxy_.dtype, device=low_specxy_.device
        )
        min_len = min(low_specxy_.size(-1), out_freq_dim)
        low_specxy[:, :, :min_len] = low_specxy_[:, :, :min_len]

        # 5. التحويل العكسي وتصحيح الطاقة
        low_xy = torch.fft.irfft(low_specxy, n=self.total_len, dim=-1)
        low_xy = low_xy * self.length_ratio

        # 6. استخراج الجزء الخاص بالمستقبل فقط
        return low_xy[:, :, -self.pred_len:]


# ==========================================
# 2. طبقة التقييس العكسي (RevIN)
# ==========================================
class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=True):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self._init_params()

    def forward(self, x, mode: str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError
        return x

    def _init_params(self):
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        self.mean = torch.mean(x, dim=1, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        x = x + self.mean
        return x


# ==========================================
# 3. مكون التفكيك الزمني (Series Decomposition)
# ==========================================
class moving_avg(nn.Module):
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
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


# ==========================================
# 4. النموذج المدمج (Complex-Freq DLinear + RevIN)
# ==========================================
class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.individual = getattr(configs, 'individual', False)
        self.cut_freq = getattr(configs, 'cut_freq', 0.5)  # الافتراضي: حفظ 50% من الترددات
        kernel_size = 25

        self.revin = RevIN(num_features=self.enc_in)
        self.decomp = series_decomp(kernel_size)

        # الاتجاه في المجال الزمني
        self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)
        self.Linear_Trend.weight = nn.Parameter(
            (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len])
        )

        # الموسمية في المجال الترددي المركب
        self.Freq_Seasonal = ComplexFreqLinear(
            self.seq_len, self.pred_len, self.enc_in, self.individual, cut_freq=self.cut_freq
        )

    def forward(self, x):
        # x: [Batch, seq_len, channels]
        x = self.revin(x, 'norm')

        seasonal_init, trend_init = self.decomp(x)
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)

        trend_output = self.Linear_Trend(trend_init)
        seasonal_output = self.Freq_Seasonal(seasonal_init)

        x_pred = (seasonal_output + trend_output).permute(0, 2, 1)
        x_pred = self.revin(x_pred, 'denorm')

        return x_pred
