import torch.fft
import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
from einops import rearrange
from pytorch_wavelets import DWT2D, IDWT2D  # 导入1D和2D DWT
from cls_model_2 import Illumination_classifier, LKA
from torchvision.utils import save_image
import os

class Freprocess(nn.Module):
    def __init__(self, channels):
        super(Freprocess, self).__init__()
        # self.pre1 = nn.Conv2d(channels,channels,1,1,0)
        self.pre1 = nn.Conv2d(channels, channels, 1, 1, 0)
        self.pre2 = nn.Conv2d(channels, channels, 1, 1, 0)
        self.amp_fuse = nn.Sequential(nn.Conv2d(2 * channels, channels, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                      nn.Conv2d(channels, channels, 1, 1, 0))
        self.pha_fuse = nn.Sequential(nn.Conv2d(2 * channels, channels, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                      nn.Conv2d(channels, channels, 1, 1, 0))
        self.sks = nn.Sequential(nn.Conv2d(channels, channels, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                 nn.Conv2d(channels, channels, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                 nn.Conv2d(channels, channels, 3, 1, 1))
        self.lka = LKA(channels, channels)
        self.post = nn.Conv2d(channels, channels, 1, 1, 0)
        self.linear1 = nn.Linear(in_features=channels, out_features=channels)
        self.linear2 = nn.Linear(in_features=channels, out_features=1)
        self.global_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, ir, vis):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dwt2d = DWT2D(wave='haar').to(device)  # 使用Haar小波
        idwt2d = IDWT2D(wave='haar').to(device)  # 使用与DWT相同的Haar小波
        Yl_ir, Yh_ir = dwt2d(ir)
        ep = self.sks(ir) + self.lka(ir)
        pooled = self.global_pool(ep)
        x = nn.Sigmoid()(pooled)
        Yl_ir *= (1 + x)
        out_1 = idwt2d((Yl_ir, Yh_ir))
        _, _, H, W = ir.shape
        irF = torch.fft.rfft2(self.pre1(ir) + 1e-8, norm='backward')
        visF = torch.fft.rfft2(self.pre2(vis) + 1e-8, norm='backward')
        irF_amp = torch.abs(irF)
        irF_pha = torch.angle(irF)
        visF_amp = torch.abs(visF)
        visF_pha = torch.angle(visF)
        amp_fuse = self.amp_fuse(torch.cat([irF_amp, visF_amp], 1))
        pha_fuse = self.pha_fuse(torch.cat([irF_pha, visF_pha], 1))

        real = amp_fuse * torch.cos(pha_fuse) + 1e-8
        imag = amp_fuse * torch.sin(pha_fuse) + 1e-8
        out_2 = torch.complex(real, imag) + 1e-8
        out_2 = torch.abs(torch.fft.irfft2(out_2, s=(H, W), norm='backward'))

        out_3 = out_2 + out_1
        return self.post(out_3)


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        a = (x - mu) / torch.sqrt(sigma + 1e-5)
        return a * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class DFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(DFFN, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.patch_size = 8

        self.dim = dim
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)

        self.fft = nn.Parameter(torch.ones((hidden_features * 2, 1, 1, self.patch_size, self.patch_size // 2 + 1)))
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x_patch = rearrange(x, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size,
                            patch2=self.patch_size)
        x_patch_fft = torch.fft.rfft2(x_patch.float())
        x_patch_fft = x_patch_fft * self.fft
        x_patch = torch.fft.irfft2(x_patch_fft, s=(self.patch_size, self.patch_size))
        x = rearrange(x_patch, 'b c h w patch1 patch2 -> b c (h patch1) (w patch2)', patch1=self.patch_size,
                      patch2=self.patch_size)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)

        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class noCross_FSAS(nn.Module):
    def __init__(self, dim, bias):
        super(noCross_FSAS, self).__init__()
        self.patch_size = 8
        self.to_hidden = nn.Conv2d(dim, dim * 6, kernel_size=1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(dim * 6, dim * 6, kernel_size=3, stride=1, padding=1, groups=dim * 6, bias=bias)
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm = LayerNorm(dim * 2, LayerNorm_type='WithBias')

    def forward(self, x1, x2):
        hidden_1 = self.to_hidden(x1)
        hidden_2 = self.to_hidden(x2)
        q1, k1, v1 = self.to_hidden_dw(hidden_1).chunk(3, dim=1)
        q2, k2, v2 = self.to_hidden_dw(hidden_2).chunk(3, dim=1)

        q_patch_1 = rearrange(q1, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size,
                              patch2=self.patch_size)
        k_patch_1 = rearrange(k1, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size,
                              patch2=self.patch_size)
        q_fft_1 = torch.fft.rfft2(q_patch_1.float())
        k_fft_1 = torch.fft.rfft2(k_patch_1.float())
        out_1 = q_fft_1 * k_fft_1
        out_1 = torch.fft.irfft2(out_1, s=(self.patch_size, self.patch_size))
        out_1 = rearrange(out_1, 'b c h w patch1 patch2 -> b c (h patch1) (w patch2)', patch1=self.patch_size,
                          patch2=self.patch_size)
        out_1 = self.norm(out_1)
        output_1 = v1 * out_1

        output_1 = self.project_out(output_1)

        q_patch_2 = rearrange(q2, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size,
                              patch2=self.patch_size)
        k_patch_2 = rearrange(k2, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size,
                              patch2=self.patch_size)
        q_fft_2 = torch.fft.rfft2(q_patch_2.float())
        k_fft_2 = torch.fft.rfft2(k_patch_2.float())
        out_2 = q_fft_2 * k_fft_2
        out_2 = torch.fft.irfft2(out_2, s=(self.patch_size, self.patch_size))
        out_2 = rearrange(out_2, 'b c h w patch1 patch2 -> b c (h patch1) (w patch2)', patch1=self.patch_size,
                          patch2=self.patch_size)
        out_2 = self.norm(out_2)
        output_2 = v2 * out_2
        output_2 = self.project_out(output_2)

        out_3 = q_fft_1 * k_fft_2
        out_3 = torch.fft.irfft2(out_3, s=(self.patch_size, self.patch_size))
        out_3 = rearrange(out_3, 'b c h w patch1 patch2 -> b c (h patch1) (w patch2)', patch1=self.patch_size,
                          patch2=self.patch_size)
        output_3 = v2 * out_3
        output_3 = self.project_out(output_3)

        out_4 = q_fft_2 * k_fft_1
        out_4 = torch.fft.irfft2(out_4, s=(self.patch_size, self.patch_size))
        out_4 = rearrange(out_4, 'b c h w patch1 patch2 -> b c (h patch1) (w patch2)', patch1=self.patch_size,
                          patch2=self.patch_size)
        output_4 = v1 * out_4
        output_4 = self.project_out(output_4)

        return output_1 + output_3, output_2 + output_4


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)

        return x


##########################################################################
## Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
                                  nn.Conv2d(n_feat, n_feat * 2, 3, stride=1, padding=1, bias=False))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                  nn.Conv2d(n_feat, n_feat // 2, 3, stride=1, padding=1, bias=False))

    def forward(self, x):
        return self.body(x)


class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class FrequencyDomainSE(nn.Module):
    def __init__(self, channels):
        super(FrequencyDomainSE, self).__init__()
        self.pre_conv = nn.Conv2d(1, channels, 1, 1, 0)
        self.amp_se = SELayer(channels)
        self.pha_se = SELayer(channels)
        self.post_conv = nn.Conv2d(channels, 1, 1, 1, 0)

    def forward(self, x_list):
        enhanced_outputs = []
        for x in x_list:
            x = self.pre_conv(x)
            x_fft = torch.fft.rfft2(x, norm='ortho')
            amp = torch.abs(x_fft)  # Amplitude
            pha = torch.angle(x_fft)  # Phase

            amp = self.amp_se(amp)
            pha = self.pha_se(pha)

            real = amp * torch.cos(pha) + 1e-8
            imag = amp * torch.sin(pha) + 1e-8
            x_fft = torch.complex(real, imag) + 1e-8
            x_ifft = torch.fft.irfft2(x_fft, s=x.shape[-2:], norm='ortho')

            x_out = self.post_conv(x_ifft)
            enhanced_outputs.append(x_out)

        return enhanced_outputs


class convfuse_1(nn.Module):
    """
    convfuse Block
    """

    def __init__(self, in_ch, out_ch):
        super(convfuse_1, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
        )

    def forward(self, x):
        x = self.conv(x)
        x = torch.tanh(x) / 2 + 0.5
        return x


class up_conv(nn.Module):
    """
    Up Convolution Block
    """

    def __init__(self, in_ch, out_ch):
        super(up_conv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True)
        self.bn = nn.BatchNorm2d(out_ch)
        self.In = nn.InstanceNorm2d(out_ch, affine=True, track_running_stats=True)
        self.lrelu = nn.LeakyReLU(0.15)

    def forward(self, x, y):
        x = F.interpolate(x, y.size()[2:], mode='bilinear', align_corners=True)
        z = self.conv(x)
        z = self.lrelu(z)
        return z


class conv_block(nn.Module):
    """
    Convolution Block
    """

    def __init__(self, in_ch, out_ch, down=False):
        super(conv_block, self).__init__()
        if down:
            stride = 2
        else:
            stride = 1
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=True),
            nn.LeakyReLU(0.15),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.LeakyReLU(0.15)
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class convfuse(nn.Module):
    """
    convfuse Block
    """

    def __init__(self, in_ch, out_ch):
        super(convfuse, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.LeakyReLU(0.15)
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, bias=False, LayerNorm_type='WithBias'):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = noCross_FSAS(dim, bias)

    def forward(self, x1, x2):
        x1_norm = self.norm1(x1)
        x2_norm = self.norm1(x2)
        x3, x4 = self.attn(x1_norm, x2_norm)
        x1 = x1 + x3
        x2 = x2 + x4

        return x1, x2


class ConvBlock(nn.Module):
    def __init__(self, channels):
        super(ConvBlock, self).__init__()
        self.Convfft = Freprocess(channels)

    def forward(self, x1, x2):
        x1 = self.Convfft(x1, x2)

        return x1


class hybird(nn.Module):
    def __init__(self, channels):
        super(hybird, self).__init__()
        self.hybirdF1 = nn.Sequential(nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=True),
                                      nn.LeakyReLU(0.1),
                                      nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
                                      nn.Sigmoid())

    def forward(self, TF_ir, TF_vis, CNN_x):
        w_1 = self.hybirdF1(torch.cat([TF_ir + TF_vis, CNN_x], dim=1))
        return (TF_ir + TF_vis) * w_1 + CNN_x * w_1


class HybridFrequencyFusion(nn.Module):
    def __init__(self, channels, next_channels):
        super(HybridFrequencyFusion, self).__init__()
        self.pre1 = nn.Conv2d(channels, channels, 1, 1, 0)
        self.pre2 = nn.Conv2d(channels, channels, 1, 1, 0)
        self.pre3 = nn.Conv2d(channels * 2, channels * 2, 1, 1, 0)
        self.amp_fuse = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(channels, channels, 1, 1, 0)
        )
        self.pha_fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(channels, channels, 1, 1, 0)
        )
        self.weight_module = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=True),
            nn.LeakyReLU(0.1),
            nn.Conv2d(channels, channels, 3, padding=1, bias=True),
            nn.Sigmoid()
        )
        self.post = nn.Conv2d(channels, next_channels, 1, 1, 0)

    def forward(self, TF_ir, TF_vis, CNN_x):
        TF = TF_ir + TF_vis
        x = torch.cat([TF, CNN_x], dim=1)
        TF_freq = torch.fft.rfft2(self.pre1(TF) + 1e-8, norm='backward')
        CNN_x_freq = torch.fft.rfft2(self.pre2(CNN_x) + 1e-8, norm='backward')
        x_freq = torch.fft.rfft2(self.pre3(x) + 1e-8, norm='backward')
        x_amp = torch.abs(x_freq)
        x_pha = torch.angle(x_freq)
        TF_amp = torch.abs(TF_freq)
        CNN_x_amp = torch.abs(CNN_x_freq)
        weights = self.weight_module(x_amp)

        TF_weighted_amp = TF_amp * weights
        CNN_weighted_amp = CNN_x_amp * weights

        amp_fuse = self.amp_fuse(torch.cat([TF_weighted_amp, CNN_weighted_amp], 1))
        x_pha = self.pha_fuse(x_pha)
        real = amp_fuse * torch.cos(x_pha) + 1e-8
        imag = amp_fuse * torch.sin(x_pha) + 1e-8
        x_weighted_freq = torch.complex(real, imag) + 1e-8
        x_reconstructed = torch.fft.irfft2(x_weighted_freq, s=(TF_ir.size(2), TF_ir.size(3)))
        return self.post(x_reconstructed)


class CNNN(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CNNN, self).__init__()
        self.CNN2 = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True),
                                  nn.LeakyReLU(0.1),
                                  nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True),
                                  nn.LeakyReLU(0.1))

    def forward(self, x1,x2,x3):
        x1 = self.CNN2(x1)
        x2 = self.CNN2(x2)
        x3 = self.CNN2(x3)
        return x1+x2+x3
def save_channels(tensor, save_path, prefix="channel"):
    """
    保存tensor的每个通道为单独的图像文件。

    :param tensor: 输入张量，形状为 [batch, C, H, W]
    :param save_path: 保存图像的路径
    :param prefix: 每个通道文件名前缀
    """
    os.makedirs(save_path, exist_ok=True)
    B, C, H, W = tensor.shape

    for b in range(B):
        for c in range(C):
            # 提取每个通道的特征图
            channel = tensor[b, c, :, :]
            # 保存通道为图像
            save_image(channel.unsqueeze(0), os.path.join(save_path, f"{prefix}_b{b}_c{c}.png"))

class PVTNet(nn.Module):
    def __init__(self, input_nc=1, output_nc=1):
        super(PVTNet, self).__init__()

        self.Maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.hybird_1 = HybridFrequencyFusion(channels=16, next_channels=16)
        self.hybird_2 = HybridFrequencyFusion(channels=16, next_channels=16)
        self.hybird_3 = HybridFrequencyFusion(channels=16, next_channels=16)
        self.hybird_4 = HybridFrequencyFusion(channels=16, next_channels=16)

        self.TFblock_1 = TransformerBlock(dim=16)
        self.TFblock_2 = TransformerBlock(dim=16)
        self.TFblock_3 = TransformerBlock(dim=16)

        self.enh = FrequencyDomainSE(channels=16)

        self.lka_1 = LKA(16, 16)
        self.lka_2 = LKA(16, 16)
        self.lka_3 = LKA(16, 16)
        self.skss_1 = nn.Sequential(nn.Conv2d(16, 16, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                    nn.Conv2d(16, 16, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                    nn.Conv2d(16, 16, 3, 1, 1))
        self.skss_2 = nn.Sequential(nn.Conv2d(16, 16, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                    nn.Conv2d(16, 16, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                    nn.Conv2d(16, 16, 3, 1, 1))
        self.skss_3 = nn.Sequential(nn.Conv2d(16, 16, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                    nn.Conv2d(16, 16, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                    nn.Conv2d(16, 16, 3, 1, 1))
        self.CNNblock_1 = ConvBlock(channels=16)
        self.CNNblock_2 = ConvBlock(channels=16)
        self.CNNblock_3 = ConvBlock(channels=16)
        self.CNNblock_4 = ConvBlock(channels=16)

        self.patch_embed = OverlapPatchEmbed(1, 16)
        self.Up_conv5 = conv_block(16, 16)
        self.Up_conv4 = conv_block(32, 16)
        self.Up_conv3 = conv_block(32, 16)
        self.Up_conv2 = conv_block(32, 16)
        self.Conv0 = convfuse_1(16, 1)
        self.rate = Illumination_classifier(input_channels=1)

    def encoder(self, img_ir, img_vis):
        img_ir_16 = self.patch_embed(img_ir)
        img_vis_16 = self.patch_embed(img_vis)
        TF_ir_1, TF_vis_1 = self.TFblock_1(img_ir_16, img_vis_16)
        TF_ir_2, TF_vis_2 = self.TFblock_2(TF_ir_1, TF_vis_1)
        TF_ir_3, TF_vis_3 = self.TFblock_3(TF_ir_2, TF_vis_2)
        TF_ir_4, TF_vis_4 = self.TFblock_3(TF_ir_3, TF_vis_3)
        CNN_1_ = self.CNNblock_1(img_ir_16, img_vis_16)
        img_ir_1 = self.lka_1(img_ir_16) + self.skss_1(img_ir_16)
        CNN_2_ = self.CNNblock_2(img_ir_1, CNN_1_)
        img_ir_2 = self.lka_2(img_ir_1) + self.skss_2(img_ir_1)
        CNN_3_ = self.CNNblock_3(img_ir_2, CNN_2_)
        img_ir_3 = self.lka_3(img_ir_2) + self.skss_2(img_ir_2)
        CNN_4_ = self.CNNblock_4(img_ir_3, CNN_3_)
        e1 = self.hybird_1(TF_ir_1, TF_vis_1, CNN_1_)
        e2 = self.hybird_2(TF_ir_2, TF_vis_2, CNN_2_)
        e3 = self.hybird_3(TF_ir_3, TF_vis_3, CNN_3_)
        e4 = self.hybird_4(TF_ir_4, TF_vis_4, CNN_4_)
        return e1, e2, e3, e4

    def decoder_conv(self, e1, e2, e3, e4):
        d1 = self.Up_conv5(e4)
        d2 = torch.cat((e3, d1), dim=1)
        d3 = self.Up_conv4(d2)
        d4 = torch.cat((e2, d3), dim=1)
        d5 = self.Up_conv3(d4)
        d6 = torch.cat((e1, d5), dim=1)
        d7 = self.Up_conv3(d6)
        out = self.Conv0(d7)
        return [out]