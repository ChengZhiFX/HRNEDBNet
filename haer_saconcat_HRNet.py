import utils
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from config import Config
import pywt

BatchNorm2d = nn.BatchNorm2d
bn_mom = 0.1

class WaveletTransformer(nn.Module):
  def __init__(self, wavelet='haar'):
    super(WaveletTransformer, self).__init__()
    self.wavelet = wavelet  # 选择小波类型，默认为 'haar'

  def forward(self, x):
    batch_size, channels, height, width = x.size()

    # 创建一个空的张量用于保存小波变换的结果
    restored = torch.zeros_like(x)

    for i in range(batch_size):
      for j in range(channels):
        img = x[i, j].cpu().numpy()  # 将每个通道的图像转换为 NumPy 数组

        # 使用 pywt 对每个通道的图像进行小波变换
        coeffs2 = pywt.dwt2(img, self.wavelet)
        LL, (LH, HL, HH) = coeffs2

        # 使用 pywt 对每个通道的高频部分进行小波逆变换
        coeffs2 = (None, (LH, HL, HH))  # LL 部分被丢弃
        restored_img = pywt.idwt2(coeffs2, self.wavelet)

        restored[i, j] = torch.tensor(restored_img, dtype=torch.float32).cuda()

      return restored

class HighResolutionModule(nn.Module):
    def __init__(self, num_branches, blocks, num_blocks, num_inchannels,
                 num_channels, fuse_method, multi_scale_output=True):
        super(HighResolutionModule, self).__init__()
        self._check_branches(
            num_branches, blocks, num_blocks, num_inchannels, num_channels)

        self.num_inchannels = num_inchannels
        self.fuse_method = fuse_method
        self.num_branches = num_branches

        self.multi_scale_output = multi_scale_output

        self.branches = self._make_branches(
            num_branches, blocks, num_blocks, num_channels)
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(inplace=False)

    def _check_branches(self, num_branches, blocks, num_blocks,
                        num_inchannels, num_channels):
        if num_branches != len(num_blocks):
            error_msg = 'NUM_BRANCHES({}) <> NUM_BLOCKS({})'.format(
                num_branches, len(num_blocks))
            raise ValueError(error_msg)

        if num_branches != len(num_channels):
            error_msg = 'NUM_BRANCHES({}) <> NUM_CHANNELS({})'.format(
                num_branches, len(num_channels))
            raise ValueError(error_msg)

        if num_branches != len(num_inchannels):
            error_msg = 'NUM_BRANCHES({}) <> NUM_INCHANNELS({})'.format(
                num_branches, len(num_inchannels))
            raise ValueError(error_msg)

    def _make_one_branch(self, branch_index, block, num_blocks, num_channels,
                         stride=1):
        downsample = None
        if stride != 1 or \
                self.num_inchannels[branch_index] != num_channels[branch_index] * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.num_inchannels[branch_index],
                          num_channels[branch_index] * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(num_channels[branch_index] * block.expansion,
                               momentum=bn_mom ),
            )

        layers = []
        layers.append(block(self.num_inchannels[branch_index],
                            num_channels[branch_index], stride, downsample))
        self.num_inchannels[branch_index] = \
            num_channels[branch_index] * block.expansion
        for i in range(1, num_blocks[branch_index]):
            layers.append(block(self.num_inchannels[branch_index],
                                num_channels[branch_index]))

        return nn.Sequential(*layers)

    def _make_branches(self, num_branches, block, num_blocks, num_channels):
        branches = []

        for i in range(num_branches):
            branches.append(
                self._make_one_branch(i, block, num_blocks, num_channels))

        return nn.ModuleList(branches)

    def _make_fuse_layers(self):
        if self.num_branches == 1:
            return None

        num_branches = self.num_branches
        num_inchannels = self.num_inchannels
        fuse_layers = []
        for i in range(num_branches if self.multi_scale_output else 1):
            fuse_layer = []
            for j in range(num_branches):
                if j > i:
                    fuse_layer.append(nn.Sequential(
                        nn.Conv2d(num_inchannels[j],
                                  num_inchannels[i],
                                  1,
                                  1,
                                  0,
                                  bias=False),
                        nn.BatchNorm2d(num_inchannels[i], momentum=bn_mom )))
                elif j == i:
                    fuse_layer.append(None)
                else:
                    conv3x3s = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            num_outchannels_conv3x3 = num_inchannels[i]
                            conv3x3s.append(nn.Sequential(
                                nn.Conv2d(num_inchannels[j],
                                          num_outchannels_conv3x3,
                                          3, 2, 1, bias=False),
                                nn.BatchNorm2d(num_outchannels_conv3x3,
                                               momentum=bn_mom )))
                        else:
                            num_outchannels_conv3x3 = num_inchannels[j]
                            conv3x3s.append(nn.Sequential(
                                nn.Conv2d(num_inchannels[j],
                                          num_outchannels_conv3x3,
                                          3, 2, 1, bias=False),
                                nn.BatchNorm2d(num_outchannels_conv3x3,
                                               momentum=bn_mom ),
                                nn.ReLU(inplace=False)))
                    fuse_layer.append(nn.Sequential(*conv3x3s))
            fuse_layers.append(nn.ModuleList(fuse_layer))

        return nn.ModuleList(fuse_layers)

    def get_num_inchannels(self):
        return self.num_inchannels

    def forward(self, x):
        if self.num_branches == 1:
            return [self.branches[0](x[0])]

        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])

        x_fuse = []
        for i in range(len(self.fuse_layers)):
            y = x[0] if i == 0 else self.fuse_layers[i][0](x[0])
            for j in range(1, self.num_branches):
                if i == j:
                    y = y + x[j]
                elif j > i:
                    width_output = x[i].shape[-1]
                    height_output = x[i].shape[-2]
                    y = y + F.interpolate(
                        self.fuse_layers[i][j](x[j]),
                        size=[height_output, width_output],
                        mode='bilinear', align_corners=True)
                else:
                    y = y + self.fuse_layers[i][j](x[j])
            x_fuse.append(self.relu(y))

        return x_fuse



class NonLocalBlock(nn.Module):
  def __init__(self, in_channels, shape):
    super(NonLocalBlock, self).__init__()

    self.in_channels = in_channels
    self.inter_channels = in_channels // 8
    inter_channels = in_channels // 8
    conv_nd = nn.Conv2d
    self.bn = BatchNorm2d(in_channels, momentum=bn_mom)

    self.w_v = nn.Sequential(
      conv_nd(in_channels=in_channels, out_channels=in_channels,
              kernel_size=1, stride=1, padding=0, bias=False)
    )

    self.w_q = nn.Sequential(
      conv_nd(in_channels=in_channels, out_channels=inter_channels,
              kernel_size=1, stride=1, padding=0, bias=False)
    )

    self.w_k = nn.Sequential(
      conv_nd(in_channels=in_channels, out_channels=inter_channels,
              kernel_size=1, stride=1, padding=0, bias=False),
    )

    self.distance = utils.gen_distance(shape).cuda()
    self.relu = nn.ReLU()

  def forward(self, x):
    batch_size = x.size(0)

    v = self.w_v(x).view(batch_size, self.in_channels, -1)
    v = v.permute(0, 2, 1)

    q = self.w_q(x).view(batch_size, self.inter_channels, -1)
    q = q.permute(0, 2, 1)
    k = self.w_k(x).view(batch_size, self.inter_channels, -1)

    relation = torch.matmul(q, k)
    relation = relation / self.distance
    relation = F.softmax(relation, dim=-1)

    y = torch.matmul(relation, v)
    y = y.permute(0, 2, 1).contiguous()
    y = y.view(batch_size, self.in_channels, *x.size()[2:])

    return self.relu(self.bn(y)) + x


class ConvBlock(torch.nn.Module):
  def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
    super().__init__()
    self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                           stride=stride, padding=padding, bias=False)
    self.bn = nn.BatchNorm2d(out_channels)
    self.relu = nn.ReLU()

  def forward(self, input):
    x = self.conv1(input)
    return self.relu(self.bn(x))


class AttentionRefinementModule(torch.nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.in_channels = in_channels
    self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
    self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    self.bn = nn.BatchNorm2d(out_channels)
    self.sigmoid = nn.Sigmoid()
    self.relu = nn.ReLU()

  def forward(self, input):
    x = self.avgpool(input)
    assert self.in_channels == x.size(1)
    x = self.conv(x)
    x = self.bn(x)
    x = self.sigmoid(x)
    x = torch.mul(input, x)

    x = self.bn(x)
    x = self.relu(x)
    return x




class SpatialAttentionModule(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        # 定义1x1卷积层，用来生成空间注意力图
        self.conv1x1 = nn.Conv2d(in_channels * 2, 1, kernel_size=1, stride=1, padding=0, bias=False)
        self.sigmoid = nn.Sigmoid()  # 用Sigmoid激活函数生成空间注意力图

    def forward(self, x,y):


        # x: 输入特征图, 形状为 [batch_size, in_channels, H, W]

        # 1. 空间最大池化
        Pmax = F.max_pool2d(x, kernel_size=x.size(2), stride=1)  # [batch_size, in_channels, 1, 1]


        # 2. 空间平均池化
        Pavg = F.avg_pool2d(x, kernel_size=x.size(2), stride=1)  # [batch_size, in_channels, 1, 1]


        # 3. 拼接最大池化和平均池化的结果
        concat = torch.cat([Pmax, Pavg], dim=1)  # [batch_size, 2 * in_channels, 1, 1]


        # 4. 通过1x1卷积生成空间注意力图
        attention_map = self.conv1x1(concat)  # [batch_size, 1, 1, 1]

        # 5. Sigmoid激活生成最终的空间注意力图
        attention_map = self.sigmoid(attention_map)  # [batch_size, 1, 1, 1]

        # 6. 将空间注意力图与输入特征图相乘，得到加权后的特征图
        out = y * attention_map  # 形状与x相同 [batch_size, in_channels, H, W]

        return out





class FeatureFusionModule(torch.nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.in_channels = in_channels
    self.out_channels = out_channels

    self.convblock = ConvBlock(in_channels=self.in_channels, out_channels=self.out_channels, stride=1)
    self.conv1 = nn.Conv2d(out_channels, out_channels, kernel_size=1)
    self.bn = nn.BatchNorm2d(out_channels)
    self.relu = nn.ReLU()
    self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=1)
    self.sigmoid = nn.Sigmoid()
    self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

  def forward(self, input_1, input_2):
    x = torch.cat((input_1, input_2), dim=1)
    assert self.in_channels == x.size(1)
    feature = self.convblock(x)

    x = self.avgpool(feature)
    x = self.relu(self.bn(self.conv1(x)))
    x = self.sigmoid(self.bn(self.conv2(x)))
    x = torch.mul(feature, x)

    x = torch.add(x, feature)

    x = self.bn(x)
    x = self.relu(x)
    return x


class EEB(nn.Module):
  def __init__(self, in_channels, out_channels, inter_scale=4):
    super(EEB, self).__init__()
    self.conv1 = nn.Conv2d(in_channels, int(in_channels / inter_scale), kernel_size=1, stride=1, padding=0)

    self.conv2 = nn.Conv2d(int(in_channels / inter_scale), int(in_channels / inter_scale), kernel_size=3, stride=1,
                           padding=1)
    self.relu = nn.ReLU()
    self.bn = nn.BatchNorm2d(int(in_channels / inter_scale))
    self.conv3 = nn.Conv2d(int(in_channels / inter_scale), int(in_channels / inter_scale), kernel_size=3, stride=1,
                           padding=1)

    self.conv4 = nn.Conv2d(int(in_channels / inter_scale), out_channels, kernel_size=1, stride=1, padding=0)
    self.bn2 = nn.BatchNorm2d(out_channels)

  def forward(self, x, relu=True):
    x = self.conv1(x)

    res = self.conv2(x)
    res = self.bn(res)
    res = self.relu(res)
    res = self.conv3(res)
    res = self.bn(res)
    res = self.relu(res)

    x = self.conv4(x + res)
    if relu:
      return self.relu(self.bn2(x))
    else:
      return self.bn2(x)


class BasicBlock(nn.Module):
  expansion = 1
  __constants__ = ['downsample']

  def __init__(self, inplanes, planes, stride=1, downsample=None):
    super(BasicBlock, self).__init__()

    self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
    self.bn1 = nn.BatchNorm2d(planes)
    self.relu = nn.ReLU(inplace=True)
    self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
    self.bn2 = nn.BatchNorm2d(planes)
    self.downsample = downsample
    self.stride = stride

  def forward(self, x):
    identity = x

    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)

    out = self.conv2(out)
    out = self.bn2(out)

    if self.downsample is not None:
      identity = self.downsample(x)

    out += identity
    out = self.relu(out)

    return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=bn_mom)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=bn_mom)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1,
                               bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion,
                                  momentum=bn_mom)
        self.relu = nn.ReLU(inplace=False)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        out = self.relu(out)

        return out

blocks_dict = {
    'BASIC': BasicBlock,
    'BOTTLENECK': Bottleneck
}
class ResNet(nn.Module):

  def __init__(self,block, layers):
    self.inplanes = 64
    super(ResNet, self).__init__()
    self.stage1_cfg = {
        'NUM_MODULES': 1,
        'NUM_BRANCHES': 1,
        'NUM_BLOCKS': [2],
        'NUM_CHANNELS': [64],
        'BLOCK': 'BOTTLENECK',
        'FUSE_METHOD': 'SUM',
    }
    self.stage2_cfg = {
        'NUM_MODULES': 1,
        'NUM_BRANCHES': 2,
        'NUM_BLOCKS': [2, 2],
        'NUM_CHANNELS': [64, 128],
        'BLOCK': 'BASIC',
        'FUSE_METHOD': 'SUM',
    }
    self.stage3_cfg = {
        'NUM_MODULES': 1,
        'NUM_BRANCHES': 3,
        'NUM_BLOCKS': [2, 2, 2],
        'NUM_CHANNELS': [64, 128, 256],
        'BLOCK': 'BASIC',
        'FUSE_METHOD': 'SUM',
    }
    self.stage4_cfg = {
        'NUM_MODULES': 1,
        'NUM_BRANCHES': 4,
        'NUM_BLOCKS': [2, 2, 2, 2],
        'NUM_CHANNELS': [64, 128, 256,512],
        'BLOCK': 'BASIC',
        'FUSE_METHOD': 'SUM',
    }


    num_channels = self.stage1_cfg['NUM_CHANNELS'][0]
    block = blocks_dict[self.stage1_cfg['BLOCK']]
    num_blocks = self.stage1_cfg['NUM_BLOCKS'][0]
    # self.layer1 = self._make_layer(block, 64, num_channels, num_blocks)
    stage1_out_channel = block.expansion * num_channels


    num_channels = self.stage2_cfg['NUM_CHANNELS']
    block = blocks_dict[self.stage2_cfg['BLOCK']]
    num_channels = [
        num_channels[i] * block.expansion for i in range(len(num_channels))]
    self.transition1 = self._make_transition_layer(
        [stage1_out_channel], num_channels)
    self.stage2, pre_stage_channels = self._make_stage(
        self.stage2_cfg, num_channels)


    num_channels = self.stage3_cfg['NUM_CHANNELS']
    block = blocks_dict[self.stage3_cfg['BLOCK']]
    num_channels = [
        num_channels[i] * block.expansion for i in range(len(num_channels))]
    self.transition2 = self._make_transition_layer(
        pre_stage_channels, num_channels)
    self.stage3, pre_stage_channels = self._make_stage(
        self.stage3_cfg, num_channels)


    num_channels = self.stage4_cfg['NUM_CHANNELS']
    block = blocks_dict[self.stage4_cfg['BLOCK']]
    num_channels = [
        num_channels[i] * block.expansion for i in range(len(num_channels))]
    self.transition3 = self._make_transition_layer(
        pre_stage_channels, num_channels)
    self.stage4, pre_stage_channels = self._make_stage(
        self.stage4_cfg, num_channels, multi_scale_output=True)

    self.wavelet_transformer = WaveletTransformer()

    self.conv1s = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                           bias=False)
    self.bn1s = nn.BatchNorm2d(64)
    self.relu1s = nn.ReLU(inplace=True)

    self.conv1w = nn.Conv2d(3, 64, kernel_size=5, stride=2, padding=2)
    self.bn1w = nn.BatchNorm2d(64)
    self.relu1w = nn.ReLU(inplace=True)

    self.conv2w = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                           bias=False)
    self.bn2w = nn.BatchNorm2d(64)
    self.relu2w = nn.ReLU(inplace=True)

    self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                           bias=False)
    self.bn1 = nn.BatchNorm2d(64)
    self.relu = nn.ReLU(inplace=True)
    self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=0, ceil_mode=True)  # change
    self.maxpools = nn.MaxPool2d(kernel_size=3, stride=2, padding=0, ceil_mode=True)
    self.layer1 = self._make_layer(block, 64, layers[0])
    self.conv2 = nn.Conv2d(64, 256, kernel_size=7, stride=2, padding=3,
                           bias=False)
    self.bn2 = nn.BatchNorm2d(256)
    self.relu2 = nn.ReLU(inplace=True)


    self.layer1s = self._make_layer(block, 64, layers[0])
    self.layer2s = self._make_layer(block, 128, layers[1], stride=2)
    self.inplanes = 64
    self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
    self.layer3l = self._make_layer(block, 256, layers[2], stride=2)
    self.layer4l = self._make_layer(block, 512, layers[3], stride=2)  # different

    self.cons_conv = nn.Conv2d(3, 3, kernel_size=5, stride=1, bias=False, padding=2)

    self.inplanes = 128
    self.layer3h = self._make_layer(block, 256, layers[2], stride=1)
    self.layer4h = self._make_layer(block, 512, layers[3], stride=1)

    self.eeb1 = EEB(64, 1)
    self.eeb2 = EEB(128, 1)
    self.eeb3h = EEB(256, 1)
    self.eeb4h = EEB(512, 1)
    self.eeb3l = EEB(256, 1)
    self.eeb4l = EEB(512, 1)

    self.eeb_merge = nn.Sequential(nn.Conv2d(6, 1, kernel_size=3, stride=1, padding=1, bias=False),
                                   nn.BatchNorm2d(1))

    self.arm1 = AttentionRefinementModule(256, 256)
    self.arm2 = AttentionRefinementModule(512, 512)
    self.ffm = FeatureFusionModule(256 + 512, 256)



    self.non_local2 = NonLocalBlock(512, 64)



    self.sa1 = SpatialAttentionModule(128)
    self.sa2 = SpatialAttentionModule(128)
    self.sa3 = SpatialAttentionModule(128)



    self.down_channel4h = nn.Conv2d(512, 256, kernel_size=1, stride=1, padding=0, bias=False)

    self.down_channel1 = nn.Sequential(
      nn.Conv2d(256, 64, kernel_size=3, stride=1, padding=1, bias=False),
      nn.BatchNorm2d(64),
      self.relu
    )
    self.down_channel2 = nn.Sequential(
      nn.Conv2d(64, 16, kernel_size=3, stride=1, padding=1, bias=False),
      nn.BatchNorm2d(16),
      self.relu
    )
    self.down_channel3 = nn.Sequential(
      nn.Conv2d(16, 2, kernel_size=3, stride=1, padding=1, bias=False),
      nn.BatchNorm2d(2)
      # self.relu,
      # nn.Conv2d(8, 2, kernel_size=3, stride=1, padding=1, bias=False)

    )



    self.down_channelstage3one = nn.Sequential(
      nn.Conv2d(64, 256, kernel_size=3, stride=1, padding=1, bias=False),
      nn.BatchNorm2d(256),
      self.relu
    )
    self.down_channelstage3two = nn.Sequential(
      nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
      nn.BatchNorm2d(256),
      self.relu
    )
    self.down_channelstage4one = nn.Sequential(
      nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
      nn.BatchNorm2d(128),
      self.relu
    )
    self.down_channelstage4two = nn.Sequential(
      nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1, bias=False),
      nn.BatchNorm2d(128),
      self.relu
    )
    self.down_channelstage4three = nn.Sequential(
      nn.Conv2d(512, 128, kernel_size=3, stride=1, padding=1, bias=False),
      nn.BatchNorm2d(128),
      self.relu
    )

    self.down_channelnonlocal2 = nn.Sequential(
      nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1, bias=False),
      nn.BatchNorm2d(256),
      self.relu
    )
    self.down_channelconcat = nn.Sequential(
      nn.Conv2d(2048, 512, kernel_size=3, stride=1, padding=1, bias=False),
      nn.BatchNorm2d(512),
      self.relu
    )
    self.upsample = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)  # 128×128 → 512×512



  def _make_layer(self, block, planes, blocks, stride=1):
    downsample = None
    if stride != 1 or self.inplanes != planes * block.expansion:
      downsample = nn.Sequential(
        nn.Conv2d(self.inplanes, planes * block.expansion,
                  kernel_size=1, stride=stride, bias=False),
        nn.BatchNorm2d(planes * block.expansion),
      )

    layers = []
    layers.append(block(self.inplanes, planes, stride, downsample))
    self.inplanes = planes * block.expansion
    for i in range(1, blocks):
      layers.append(block(self.inplanes, planes))

    return nn.Sequential(*layers)

  def _make_transition_layer(
          self, num_channels_pre_layer, num_channels_cur_layer):
      num_branches_cur = len(num_channels_cur_layer)
      num_branches_pre = len(num_channels_pre_layer)

      transition_layers = []
      for i in range(num_branches_cur):
          if i < num_branches_pre:
              if num_channels_cur_layer[i] != num_channels_pre_layer[i]:
                  transition_layers.append(nn.Sequential(
                      nn.Conv2d(num_channels_pre_layer[i],
                                num_channels_cur_layer[i],
                                3,
                                1,
                                1,
                                bias=False),
                      nn.BatchNorm2d(
                          num_channels_cur_layer[i], momentum=bn_mom),
                      nn.ReLU(inplace=False)))
              else:
                  transition_layers.append(None)
          else:
              conv3x3s = []
              for j in range(i + 1 - num_branches_pre):
                  inchannels = num_channels_pre_layer[-1]
                  outchannels = num_channels_cur_layer[i] \
                      if j == i - num_branches_pre else inchannels
                  conv3x3s.append(nn.Sequential(
                      nn.Conv2d(
                          inchannels, outchannels, 3, 2, 1, bias=False),
                      nn.BatchNorm2d(outchannels, momentum=bn_mom),
                      nn.ReLU(inplace=False)))
              transition_layers.append(nn.Sequential(*conv3x3s))

      return nn.ModuleList(transition_layers)

  def _make_stage(self, layer_config, num_inchannels,
                  multi_scale_output=True):
      num_modules = layer_config['NUM_MODULES']
      num_branches = layer_config['NUM_BRANCHES']
      num_blocks = layer_config['NUM_BLOCKS']
      num_channels = layer_config['NUM_CHANNELS']
      block = blocks_dict[layer_config['BLOCK']]
      fuse_method = layer_config['FUSE_METHOD']

      modules = []
      for i in range(num_modules):
          # multi_scale_output is only used last module
          if not multi_scale_output and i == num_modules - 1:
              reset_multi_scale_output = False
          else:
              reset_multi_scale_output = True
          modules.append(
              HighResolutionModule(num_branches,
                                   block,
                                   num_blocks,
                                   num_inchannels,
                                   num_channels,
                                   fuse_method,
                                   reset_multi_scale_output)
          )
          num_inchannels = modules[-1].get_num_inchannels()

      return nn.Sequential(*modules), num_inchannels

  def get_num_inchannels(self):
      return self.num_inchannels

  def forward(self, x):
    xha = self.wavelet_transformer(x)
    xha=self.conv1w(xha)
    xha = self.bn1w(xha)
    xha = self.relu1w(xha)


    x1 = self.cons_conv(x)
    x = self.conv1(x)
    x = self.bn1(x)
    x = self.relu(x)
    x = self.maxpool(x)
    x = self.layer1(x)
    # print("layer1x")
    # print(x.shape)

    x = self.conv2(x)
    x = self.bn2(x)
    x = self.relu2(x)



    x_list = []
    for i in range(self.stage2_cfg['NUM_BRANCHES']):
        if self.transition1[i] is not None:
            x_list.append(self.transition1[i](x))
        else:
            x_list.append(x)
    # print("stage2x")
    # print(x_list[0].shape)

    y_list = self.stage2(x_list)
    # print("stage2.1x")
    # print(y_list[0].shape)
    #
    # print("stage2.2x")
    # print(y_list[1].shape)

    x1 = self.conv1s(x1)
    x1 = self.bn1s(x1)
    x1 = self.relu1s(x1)
    x1 = x1 + xha

    x1 = self.maxpools(x1)
    x1 = self.layer1s(x1)
    edge1 = self.eeb1(x1)

    x1 = self.layer2s(x1)
    edge2 = self.eeb2(x1)
    edge2 = F.interpolate(edge2, scale_factor=2, mode='bilinear', align_corners=Config.align_corners)


    xh = self.layer3h(x1)
    x_list = []
    for i in range(self.stage3_cfg['NUM_BRANCHES']):
        if self.transition2[i] is not None:
            if i < self.stage2_cfg['NUM_BRANCHES']:
                x_list.append(self.transition2[i](y_list[i]))
            else:
                x_list.append(self.transition2[i](y_list[-1]))
        else:
            x_list.append(y_list[i])

    # print("stage3x")
    # print(x_list[0].shape)
    #
    # print("stage3.2x")
    # print(x_list[1].shape)
    #
    # print("stage3.3x")
    # print(x_list[2].shape)

    y_list = self.stage3(x_list)


    z_list = [y.detach().clone() for y in y_list]
    z_list[0] = F.interpolate(z_list[0], size=(32, 32), mode='bilinear', align_corners=False)
    z_list[2] = F.interpolate(z_list[2], size=(32, 32), mode='bilinear', align_corners=False)
    z_list[0] = self.down_channelstage3one(z_list[0])
    z_list[1] = self.down_channelstage3two(z_list[1])
    x_stage3 = z_list[0] + z_list[1] + z_list[2]
    # print("stage3z")
    # print(x_stage3.shape)


    edge3h = self.eeb3h(xh)
    edge3h = F.interpolate(edge3h, scale_factor=2, mode='bilinear', align_corners=Config.align_corners)

    # print("edge3h")
    # print(edge3h.shape)

    edge3l = self.eeb3l(x_stage3)
    edge3l = F.interpolate(edge3l, scale_factor=4, mode='bilinear', align_corners=Config.align_corners)

    # print("edge3l")
    # print(edge3l.shape)

    xh = self.layer4h(xh)

    # print("layer4hx")
    # print(xh.shape)



    x_list = []
    for i in range(self.stage4_cfg['NUM_BRANCHES']):
        if self.transition3[i] is not None:
            if i < self.stage3_cfg['NUM_BRANCHES']:
                x_list.append(self.transition3[i](y_list[i]))
            else:
                x_list.append(self.transition3[i](y_list[-1]))
        else:
            x_list.append(y_list[i])

    # print("stage4.1x")
    # print(x_list[0].shape)
    # print("stage4.2x")
    # print(x_list[1].shape)


    y_list = self.stage4(x_list)

    # print("stage4.1x")
    # print(y_list[0].shape)
    #

    z_list = y_list
    # z_list[2] = self.ca4(z_list[3],z_list[2])
    # z_list[1] = self.ca3(z_list[2],z_list[1])
    #
    # z_list[0] = self.ca2(z_list[1], z_list[0])
    z_list[0] = self.down_channelstage4one(z_list[0])
    z_list[2] = self.down_channelstage4two(z_list[2])
    z_list[3] = self.down_channelstage4three(z_list[3])


    z_list[1] = F.interpolate(z_list[1], size=(64, 64), mode='bilinear', align_corners=False)
    z_list[2] = F.interpolate(z_list[2], size=(64, 64), mode='bilinear', align_corners=False)
    z_list[3] = F.interpolate(z_list[3], size=(64, 64), mode='bilinear', align_corners=False)

    z_list[1] = self.sa1(z_list[0],z_list[1])
    # print("stage4.1x")
    # print(y_list[0].shape)
    z_list[2] = self.sa2(z_list[1],z_list[2])
    z_list[3] = self.sa3(z_list[2],z_list[3])
    # print("stage4.1x")
    # print(y_list[0].shape)
    x_stage4 = torch.cat([z_list[0], z_list[1], z_list[2], z_list[3]], dim=1)
    # x_stage4 = self.down_channelconcat(x_stage4)
    x_stage4 = x_stage4 + xh
    xl_arm2 = self.arm2(x_stage4)
    non_local2 = self.non_local2(xl_arm2)


    edge4h = self.eeb4h(xh)
    edge4h = F.interpolate(edge4h, scale_factor=2, mode='bilinear', align_corners=Config.align_corners)
    edge4l = self.eeb4l(x_stage4 )
    edge4l = F.interpolate(edge4l, scale_factor=2, mode='bilinear', align_corners=Config.align_corners)


    edge = self.eeb_merge(torch.cat((edge1, edge2, edge3h, edge3l, edge4h, edge4l), dim=1))
    edge = self.upsample(edge)  # 上采样到 512×512

    non_local2 = self.down_channelnonlocal2(non_local2)

    # x_merge = self.ffm(xh + non_local2, self.down_channel4h(xh) + non_local1)

    x = F.interpolate(non_local2, scale_factor=2, mode='bilinear', align_corners=Config.align_corners)
    x = self.down_channel1(x)

    x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=Config.align_corners)
    x = self.down_channel2(x)

    x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=Config.align_corners)
    x = self.down_channel3(x)

    return x, edge
    # return x


def get_seg_model():
  model = ResNet(BasicBlock, [3, 4, 6, 3])
  return model

