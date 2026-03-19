import math
import torch
from torch import nn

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
        self.conv0 = nn.Conv2d(in_ch, out_ch, 5, padding=2, groups=64)
        self.conv_spatial = nn.Conv2d(in_ch, out_ch, 7, stride=1, padding=9, groups=64, dilation=3)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        input = x
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        attn = self.conv1(attn)
        attn = input * attn
        attn = input + attn

        return attn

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
        self.conv2 = reflect_conv(in_channels=16, out_channels=64)
        self.conv3 = reflect_conv(in_channels=64, out_channels=64)
        self.conv4 = reflect_conv(in_channels=128, out_channels=64)
        self.conv5 = reflect_conv(in_channels=192, out_channels=64)
        # self.block = block(in_channels=32, out_channels=64)
        self.LKA = LKA(64,64)

        self.linear1 = nn.Linear(in_features=256, out_features=256)
        self.linear2 = nn.Linear(in_features=256, out_features=2)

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

    def forward(self, x):
        model = YourNet()
        activate = nn.LeakyReLU(inplace=True)
        x = activate(self.conv1(x))  #16
        x = activate(self.conv2(x))  #64
        x = activate(self.LKA(x))    #64-64 channels
        # output5 = model(x)
        # print("x:", output5.shape)
        x1 = activate(self.conv3(x))  #x1=64
        # output6 = model(x1)
        # print("x1:", output6.shape)
        x2 = torch.cat((x1,x), dim=1)    #x2=128
        x3 = activate(self.conv4(x2)) #x3=64
        x4 = torch.cat((x3,x2), dim=1)   #192
        x5 = activate(self.conv5(x4))  # 64
        x6 = torch.cat((x5, x4), dim=1)  # 256
        x = nn.AdaptiveAvgPool2d(1)(x6)  #256
        x = x.view(x.size(0), -1)
        x = self.linear1(x)
        # x = activate(x)
        x = self.linear2(x)
        x = nn.ReLU()(x)  # 设置ReLU激活函数，过滤负值
        # x = nn.Sigmoid()(x)
        # x = nn.ReLU(inplace=True)(x)
        return x
