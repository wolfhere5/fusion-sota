
import math
import torch
from torch import nn
import torch.nn.functional as F
from mmcv.cnn.bricks import ConvModule, build_activation_layer, build_norm_layer
# from models.common import reflect_conv
# class convfuse(nn.Module):
#     """
#     convfuse Block
#     """
#     def __init__(self, in_ch, out_ch):
#         super(convfuse, self).__init__()
#         self.conv = nn.Sequential(
#             nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
#             nn.BatchNorm2d(out_ch),
#             nn.ReLU(inplace=True))
#
#     def forward(self, x):
#         x = self.conv(x)
#         return x
def Sobelxy(x):
    kernelx = [[-1, 0, 1],
              [-2,0 , 2],
              [-1, 0, 1]]
    kernely = [[1, 2, 1],
              [0,0 , 0],
              [-1, -2, -1]]
    kernelx = torch.FloatTensor(kernelx).unsqueeze(0).unsqueeze(0)
    kernely = torch.FloatTensor(kernely).unsqueeze(0).unsqueeze(0)
    # weightx = nn.Parameter(data=kernelx, requires_grad=False).cuda()
    # weighty = nn.Parameter(data=kernely, requires_grad=False).cuda()
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    weightx = nn.Parameter(data=kernelx, requires_grad=False).to(device)
    weighty = nn.Parameter(data=kernely, requires_grad=False).to(device)
    sobelx=F.conv2d(x, weightx, padding=1)
    sobely=F.conv2d(x, weighty, padding=1)
    return torch.abs(sobelx)+torch.abs(sobely)
class DynamicConv2d(nn.Module):  ### IDConv
    def __init__(self,
                 dim,
                 kernel_size=3,
                 reduction_ratio=4,
                 num_groups=1,
                 bias=True):
        super().__init__()
        assert num_groups > 1, f"num_groups {num_groups} should > 1."
        self.num_groups = num_groups
        self.K = kernel_size
        self.bias_type = bias
        self.weight = nn.Parameter(torch.empty(num_groups, dim, kernel_size, kernel_size), requires_grad=True)
        self.pool = nn.AdaptiveAvgPool2d(output_size=(kernel_size, kernel_size))
        self.proj = nn.Sequential(
            ConvModule(dim,
                       dim // reduction_ratio,
                       kernel_size=1,
                       # norm_cfg=dict(type='BN2d'),
                       norm_cfg=None,
                       act_cfg=dict(type='LeakyReLU', negative_slope=0.15)),
            nn.Conv2d(dim // reduction_ratio, dim * num_groups, kernel_size=1), )

        if bias:
            self.bias = nn.Parameter(torch.empty(num_groups, dim), requires_grad=True)
        else:
            self.bias = None

        self.reset_parameters()

    def reset_parameters(self):#这个方法使用截断正态分布初始化weight和bias（如果存在）。
        nn.init.trunc_normal_(self.weight, std=0.02)
        if self.bias is not None:
            nn.init.trunc_normal_(self.bias, std=0.02)

    def forward(self, x):

        B, C, H, W = x.shape
        scale = self.proj(self.pool(x)).reshape(B, self.num_groups, C, self.K, self.K)#print(self.num_groups)==2
        # print(self.num_groups)
        weight = scale * self.weight.unsqueeze(0)
        weight = torch.sum(weight, dim=1, keepdim=False)
        weight = weight.reshape(-1, 1, self.K, self.K)

        if self.bias is not None:
            scale = self.proj(torch.mean(x, dim=[-2, -1], keepdim=True))
            scale = torch.softmax(scale.reshape(B, self.num_groups, C), dim=1)
            bias = scale * self.bias.unsqueeze(0)
            bias = torch.sum(bias, dim=1).flatten(0)
        else:
            bias = None

        x = F.conv2d(x.reshape(1, -1, H, W),
                     weight=weight,
                     padding=self.K // 2,
                     groups=B * C,
                     bias=bias)

        return x.reshape(B, C, H, W)
class YourNet(nn.Module):
    def __init__(self):
        super(YourNet, self).__init__()
        '''your code here'''


    def forward(self, x):
        # 接下来要在forward部分查看通道数
        '''your code here'''
        print('xx的大小为', x.shape)
        return x

class block(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(block, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True)
        self.norm = nn.BatchNorm2d(out_ch)
        # self.conv = nn.Conv2d(dim, dim, 1)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x

class LKA(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(LKA, self).__init__()
        self.conv0 = nn.Conv2d(in_ch, out_ch, 5, padding=2, groups=2)
        self.conv_spatial = nn.Conv2d(out_ch, out_ch, 7, stride=1, padding=9, groups=2, dilation=3)
        self.conv1 = nn.Conv2d(out_ch, out_ch, 1)
        self.em = nn.Conv2d(in_ch, out_ch, 1)
        # self.in_ch = in_ch
        # self.out_ch = out_ch

    def forward(self, x):
        # if self.in_ch != self.out_ch:
        #     input = self.em(x)
        # else :
        #     input = x
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        attn = self.conv1(attn)
        attn = x * attn
        attn = x + attn

        return attn

# class LKA_e(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super(LKA_e, self).__init__()
#         self.conv0 = nn.Conv2d(in_ch, out_ch, 5, padding=2, groups=2)
#         self.conv_spatial = nn.Conv2d(out_ch, out_ch, 7, stride=1, padding=9, groups=2, dilation=3)
#         self.conv1 = nn.Conv2d(out_ch, out_ch, 1)
#         self.em = nn.Conv2d(in_ch, out_ch, 1)
#         self.in_ch = in_ch
#         self.out_ch = out_ch
#
#     def forward(self, x):
#         if self.in_ch != self.out_ch:
#             input = self.em(x)
#         else :
#             input = x
#         attn = self.conv0(x)
#         attn = self.conv_spatial(attn)
#         attn = self.conv1(attn)
#         attn = input * attn
#         attn = input + attn
#
#         return attn
class reflect_conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, pad=1):
        super(reflect_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(pad),
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                      padding=0)
        )

    def forward(self, x):
        out = self.conv(x)
        return out

class Illumination_classifier(nn.Module):
    def __init__(self, input_channels, init_weights=True):
        super(Illumination_classifier, self).__init__()
        self.conv1 = reflect_conv(in_channels=input_channels, out_channels=16)
        self.conv2 = reflect_conv(in_channels=input_channels, out_channels=16)
        # self.conv2 = reflect_conv(in_channels=16, out_channels=64)
        # self.conv3 = reflect_conv(in_channels=64, out_channels=64)
        # self.conv4 = reflect_conv(in_channels=128, out_channels=64)
        # self.conv5 = reflect_conv(in_channels=192, out_channels=64)
        # self.block = block(in_channels=32, out_channels=64)
        self.LKA1 = LKA(16,16)
        self.LKA2 = LKA(16, 16)
        self.dynamic16_1 = DynamicConv2d(dim=16, kernel_size=3, num_groups=2)
        self.dynamic16_2 = DynamicConv2d(dim=16, kernel_size=3, num_groups=2)
        self.dynamic32_1 = DynamicConv2d(dim=32, kernel_size=3, num_groups=2)
        self.dynamic32_2 = DynamicConv2d(dim=32, kernel_size=3, num_groups=2)
        self.linear1 = nn.Linear(in_features=64, out_features=64)
        self.linear2 = nn.Linear(in_features=64, out_features=1)
        self.linear3 = nn.Linear(in_features=64, out_features=64)
        self.linear4 = nn.Linear(in_features=64, out_features=1)
        if init_weights:
            self._initialize_weights()

    def _initialize_weights(self):
        """
        初始化权重

        :return:
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(0.5)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()

    def forward(self, x1,x2):
        activate = nn.LeakyReLU(inplace=True)
        x1_1 = activate(self.conv1(x1))
        x2_1 = activate(self.conv2(x2))
        x1_2= activate(self.LKA1(x1_1))
        x2_2 = activate(self.LKA2(x2_1))

        x1_3 = self.dynamic16_1(x1_2)
        x2_3 = self.dynamic16_1(x2_2)

        x1_4 = torch.cat((x1_2, x1_3), dim=1)
        x2_4 = torch.cat((x2_2, x2_3), dim=1)

        x1_5 = self.dynamic32_1(x1_4)
        x2_5 = self.dynamic32_1(x2_4)

        x1_6 = torch.cat((x1_5, x1_4), dim=1)
        x2_6 = torch.cat((x2_5, x2_4), dim=1)

        # x1_7 = nn.AdaptiveAvgPool2d(1)(x1_6)
        # x1_8 = x1_7.view(x1_7.size(0), -1)
        # x1_9 = self.linear1(x1_8)
        # x1_10 = self.linear2(x1_9)
        # x1_11 = nn.ReLU()(x1_10)  # 设置ReLU激活函数，过滤负值
        #
        # x2_7 = nn.AdaptiveAvgPool2d(1)(x2_6)
        # x2_8 = x2_7.view(x2_7.size(0), -1)
        # x2_9 = self.linear3(x2_8)
        # x2_10 = self.linear4(x2_9)
        # x2_11 = nn.ReLU()(x2_10)  # 设置ReLU激活函数，过滤负值
        max_pool_x1 = nn.AdaptiveMaxPool2d(1)(x1_6)
        max_pool_x2 = nn.AdaptiveMaxPool2d(1)(x2_6)
        avg_pool_x1 = nn.AdaptiveAvgPool2d(1)(x1_6)
        avg_pool_x2 = nn.AdaptiveAvgPool2d(1)(x2_6)

        # 将池化结果求和
        # sum_x1 = torch.add(max_pool_x1, avg_pool_x1)
        # sum_x2 = torch.add(max_pool_x2, avg_pool_x2)
        sum_x1 = torch.sum(max_pool_x1) + torch.sum(avg_pool_x1)
        sum_x2 = torch.sum(max_pool_x2) + torch.sum(avg_pool_x2)

        # a = x1_11 / (x2_11 + x1_11)
        # b = x2_11 / (x2_11 + x1_11)
        a = sum_x1 / (sum_x1 + sum_x2)
        b = sum_x2 / (sum_x1 + sum_x2)
        return a, b
