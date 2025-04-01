from functools import partial
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_dct
import torchvision.models as models
from timm.models.layers import trunc_normal_, DropPath
from  timm.models.layers.cbam import *
from segmentation_models_pytorch.base import modules as md

from lib.utils.utils import BayarConv2d

# from mmcv_custom import load_checkpoint  实在加载不了就装一下这个
# from mmseg.utils import get_root_logger
# from mmseg.models.builder import BACKBONES



class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":   # this
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

class Block(nn.Module):
    r""" ConvNeXt Block. There are two equivalent implementations:
    (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> GELU -> 1x1 Conv; all in (N, C, H, W)
    (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> GELU -> Linear; Permute back
    We use (2) as we find it slightly faster in PyTorch
    
    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
    """
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim) # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim) # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x

# @BACKBONES.register_module()
class ConvNeXt(nn.Module):
    r""" ConvNeXt
        A PyTorch impl of : `A ConvNet for the 2020s`  -
          https://arxiv.org/pdf/2201.03545.pdf

    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """
    def __init__(self, in_chans=3, depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], 
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3],   # out_indices?
                 ):
        super().__init__()
        self.num_classes = 2
        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], data_format="channels_first")
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                    LayerNorm(dims[i], data_format="channels_first"),
                    nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList() # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates=[x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[Block(dim=dims[i], drop_path=dp_rates[cur + j], layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.out_indices = out_indices

        norm_layer = partial(LayerNorm, eps=1e-6, data_format="channels_first")
        for i_layer in range(4):
            layer = norm_layer(dims[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)

        self.apply(self._init_weights)
        feature_channels = (3,  96, 192, 384, 768)
        comb_features = (6, 192, 384, 768)

        self.uperdecoder = UnetDecoder(encoder_channels=feature_channels, n_blocks=4, decoder_channels=(512,256,128,64), attention_type="cbam")

        self.segmentation_head = nn.Sequential(nn.Conv2d(64, 16, kernel_size=3, padding=3 // 2), nn.Conv2d(16, 2, kernel_size=3, padding=3 // 2))
        # self.fuse = CbamModule(channels=64)  # 
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.inchannel = 64  # 开始通道数
        self.layer1 = self.make_layer(Bottleneck, 64, 3, stride=2)    # 原3463
        self.layer2 = self.make_layer(Bottleneck, 128, 4, stride=2)
        self.layer3 = self.make_layer(Bottleneck, 256, 6, stride=2)
        self.layer4 = self.make_layer(Bottleneck, 512, 3, stride=2)
        #  传参的意思
        expansion = 4
        self.dw_stride = 2
        self.down_block1 = FCUDown(inplanes=64, outplanes=96, dw_stride=self.dw_stride)
        self.up_block1 = FCUUp(inplanes=96, outplanes=64, up_stride=self.dw_stride)

        self.down_block2 = FCUDown(inplanes=128, outplanes=192, dw_stride=self.dw_stride)
        self.up_block2 = FCUUp(inplanes=192, outplanes=64, up_stride=self.dw_stride)

        self.down_block3 = FCUDown(inplanes=256, outplanes=384, dw_stride=self.dw_stride)
        self.up_block3 = FCUUp(inplanes=384, outplanes=128, up_stride=self.dw_stride)

        self.down_block4 = FCUDown(inplanes=512, outplanes=768, dw_stride=self.dw_stride)
        self.up_block4 = FCUUp(inplanes=768, outplanes=256, up_stride=self.dw_stride)

        # self.squeeze_block2 = FCUDown(inplanes=outplanes // expansion, outplanes=embed_dim, dw_stride=dw_stride)
        # self.expand_block2 = FCUUp(inplanes=embed_dim, outplanes=outplanes // expansion, up_stride=dw_stride)
        # self.squeeze_block3 = FCUDown(inplanes=outplanes // expansion, outplanes=embed_dim, dw_stride=dw_stride)
        # self.expand_block3 = FCUUp(inplanes=embed_dim, outplanes=outplanes // expansion, up_stride=dw_stride)
        # self.squeeze_block4 = FCUDown(inplanes=outplanes // expansion, outplanes=embed_dim, dw_stride=dw_stride)
        # self.expand_block4 = FCUUp(inplanes=embed_dim, outplanes=outplanes // expansion, up_stride=dw_stride)


    def make_layer(self, block, channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)  # strides=[1,1]
        layers = []
        for stride in strides:
            layers.append(block(self.inchannel, channels, stride))
            self.inchannel = channels
        return nn.Sequential(*layers)     

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def init_weights(self, pretrained=None):
        """Initialize the weights in backbone.
        Args:
            pretrained (str, optional): Path to pre-trained weights.
                Defaults to None.
        """

        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        if isinstance(pretrained, str):
            self.apply(_init_weights)
            # logger = get_root_logger()
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.001)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
            if os.path.isfile(pretrained):
                loaded_dict = torch.load(pretrained)['model']
                model_dict = self.state_dict()
                loaded_dict = {k: v for k, v in loaded_dict.items()
                            if k in model_dict.keys() and not k.startswith('lost_layer.')}  # RGB weight
                print('=> loading conv next pretrained model {} ({})'.format(pretrained, len(loaded_dict)))
                resnet50_dict = models.resnet50(pretrained=True).state_dict()
                loaded_resnet50_dict = {k: v for k, v in resnet50_dict.items() if k in model_dict}
                # print(resnet50_dict.keys)
                model_dict.update(loaded_dict)
                model_dict.update(loaded_resnet50_dict)
                self.load_state_dict(model_dict)
            else:
                print('=> Cannot load pretrained RGB')
            # load_checkpoint(self, pretrained, strict=False, logger=logger)
        elif pretrained is None:
            self.apply(_init_weights)
        else:
            raise TypeError('pretrained must be a str or None')


    def high_pass_filter(self, dct_result, cutoff=0.1):
        h,w = dct_result.shape[2:]
        mask = torch.ones_like(dct_result)
        mask[:, :, :int(h*cutoff), :] = 0
        mask[:, :, :, :int(w*cutoff)] = 0
        return dct_result * mask

    def forward(self, x):
        h, w = x.shape[2], x.shape[3] # 原始大小
        dct_img = torch_dct.dct_2d(x, norm='ortho')
        filtered_dct_img = self.high_pass_filter(dct_img, cutoff=0.2)
        x_high = torch_dct.idct_2d(filtered_dct_img, norm='ortho')  # 提取的高频图像

        # 已经有了x  x_high 都是 3channel
        rgb_features = []
        rgb_features.append(x)
        x_high = self.conv1(x_high)
        x = self.downsample_layers[0](x)   
        x = self.stages[0](x)
        
        x_exp = self.up_block1(x)
        if x_high.shape != x_exp.shape:
            x_high = F.interpolate(x_high,  size=x_exp.shape[2:], mode='bilinear', align_corners=False)
        x_high = self.layer1(x_high + x_exp)
        x_high_squ = self.down_block1(x_high)
        x = x +  x_high_squ
        rgb_features.append(x)
        
        x = self.downsample_layers[1](x)   
        x = self.stages[1](x)
        x_exp = self.up_block2(x)
        if x_high.shape != x_exp.shape:
            x_high = F.interpolate(x_high,  size=x_exp.shape[2:], mode='bilinear', align_corners=False)
        x_high = self.layer2(x_high + x_exp)
        x_high_squ = self.down_block2(x_high)
        x = x +  x_high_squ
        rgb_features.append(x)

        x = self.downsample_layers[2](x)   
        x = self.stages[2](x)
        x_exp = self.up_block3(x)
        if x_high.shape != x_exp.shape:
            x_high = F.interpolate(x_high,  size=x_exp.shape[2:], mode='bilinear', align_corners=False)
        x_high = self.layer3(x_high + x_exp)
        x_high_squ = self.down_block3(x_high)
        x = x +  x_high_squ
        rgb_features.append(x)

        x = self.downsample_layers[3](x)   
        x = self.stages[3](x)
        x_exp = self.up_block4(x)
        if x_high.shape != x_exp.shape:
            x_high = F.interpolate(x_high,  size=x_exp.shape[2:], mode='bilinear', align_corners=False)
        x_high = self.layer4(x_high + x_exp)
        x_high_squ = self.down_block4(x_high)
        x = x +  x_high_squ
        rgb_features.append(x)
        
        masks = self.uperdecoder(rgb_features)
        
        # rgb_decoderOutput = self.uperdecoder1(rgb_features)     # 16 64 150 200
        # masks = torch.cat((rgb_decoderOutput, bayar_decoder_output), dim=1)

        # fuse_features = self.fuse(masks)
        masks = self.segmentation_head(masks)  # 64 --> 2
        masks = F.interpolate(masks, [h,w], mode='bilinear', align_corners=False)
        return masks

# ----------------------
# FCU 连接模块
# ----------------------
class FCUDown(nn.Module):
    """ CNN feature maps -> Transformer patch embeddings
    """

    def __init__(self, inplanes, outplanes, dw_stride, act_layer=nn.GELU,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super(FCUDown, self).__init__()
        self.dw_stride = dw_stride

        self.conv_project = nn.Conv2d(inplanes, outplanes, kernel_size=1, stride=1, padding=0)
        self.sample_pooling = nn.AvgPool2d(kernel_size=dw_stride, stride=dw_stride)

        self.ln = LayerNorm(outplanes, data_format="channels_first")
        self.act = act_layer()

    def forward(self, x):
        x = self.conv_project(x)  # [N, C, H, W]

        # x = self.sample_pooling(x)   #.flatten(2).transpose(1, 2)
        x = self.ln(x)
        x = self.act(x)
        # x = torch.cat([x_t[:, 0][:, None, :], x], dim=1)

        return x


class FCUUp(nn.Module):
    """ Transformer patch embeddings -> CNN feature maps
    """

    def __init__(self, inplanes, outplanes, up_stride, act_layer=nn.ReLU,
                 norm_layer=partial(nn.BatchNorm2d, eps=1e-6), ):
        super(FCUUp, self).__init__()

        self.up_stride = up_stride
        self.conv_project = nn.Conv2d(inplanes, outplanes, kernel_size=1, stride=1, padding=0)
        self.bn = LayerNorm(outplanes, data_format="channels_first")
        self.act = act_layer()

    def forward(self, x):
        
        B, C, H, W = x.shape
        # [N, 197, 384] -> [N, 196, 384] -> [N, 384, 196] -> [N, 384, 14, 14]
        # x_r = x[:, 1:].transpose(1, 2).reshape(B, C, H, W)
        x = self.act(self.bn(self.conv_project(x)))

        return F.interpolate(x, size=(H * self.up_stride, W * self.up_stride))

# ----------------------
# Resnet核心模块
# ----------------------
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):      # 三层卷积 Conv2d + Shutcuts
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion*planes,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:      # Shutcuts用于构建 Conv Block 和 Identity Block
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out
    # def __init__(self, inchannel, outchannel, stride=1):
    #     super(Bottleneck, self).__init__()
    #     self.left = nn.Sequential(
    #         nn.Conv2d(inchannel, int(outchannel / 4), kernel_size=1, stride=stride, padding=0, bias=False),
    #         nn.BatchNorm2d(int(outchannel / 4)),
    #         nn.ReLU(inplace=True),
    #         nn.Conv2d(int(outchannel / 4), int(outchannel / 4), kernel_size=3, stride=1, padding=1, bias=False),
    #         nn.BatchNorm2d(int(outchannel / 4)),
    #         nn.ReLU(inplace=True),
    #         nn.Conv2d(int(outchannel / 4), outchannel, kernel_size=1, stride=1, padding=0, bias=False),
    #         nn.BatchNorm2d(outchannel),
    #     )
    #     self.shortcut = nn.Sequential()
    #     if stride != 1 or inchannel != outchannel:
    #         self.shortcut = nn.Sequential(
    #             nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
    #             nn.BatchNorm2d(outchannel)
    #         )

    # def forward(self, x):
    #     out = self.left(x)
    #     y = self.shortcut(x)
    #     out += self.shortcut(x)
    #     out = F.relu(out)
    #     return out

# ----------------------
# 解码器部分
# ----------------------
class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        use_batchnorm=True,
        attention_type=None,
    ):
        super().__init__()
        self.in_channels=in_channels
        self.out_channels = out_channels
        self.skip_channels = skip_channels
        self.conv1 = md.Conv2dReLU(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        if attention_type=="cbam":
            self.attention1 = CbamModule(channels=in_channels + skip_channels)
            self.attention2 = CbamModule(channels=out_channels)
        else:
            self.attention1 = md.Attention(attention_type, in_channels=in_channels + skip_channels)
            self.attention2 = md.Attention(attention_type, in_channels=out_channels)
        self.conv2 = md.Conv2dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        

    def forward(self, x, skip=None):
        if skip is None:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        else:
            if x.shape[-1]!=skip.shape[-1]:
                x = F.interpolate(x, [skip.shape[-2], skip.shape[-1]], mode="nearest")
        if skip is not None:
            #print(x.shape,skip.shape)
            x = torch.cat([x, skip], dim=1)
            x = self.attention1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.attention2(x)
        return x

class CenterBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, use_batchnorm=True):
        conv1 = md.Conv2dReLU(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        conv2 = md.Conv2dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        super().__init__(conv1, conv2)

# 传入参数：UnetDecoder(encoder_channels=(3,  96, 192, 384, 768), n_blocks=4, decoder_channels=(512,256,128,64), attention_type=None)
class UnetDecoder(nn.Module):
    def __init__(
        self,
        encoder_channels,
        decoder_channels,
        n_blocks=5,
        use_batchnorm=True,
        attention_type=None,
        center=False,
    ):
        super().__init__()

        if n_blocks != len(decoder_channels):
            raise ValueError(
                "Model depth is {}, but you provide `decoder_channels` for {} blocks.".format(
                    n_blocks, len(decoder_channels)
                )
            )

        # remove first skip with same spatial resolution
        encoder_channels = encoder_channels[1:]
        # reverse channels to start from head of encoder    768 384 192 96
        encoder_channels = encoder_channels[::-1]

        # computing blocks input and output channels
        head_channels = encoder_channels[0]
        in_channels = [head_channels] + list(decoder_channels[:-1])
        skip_channels = list(encoder_channels[1:]) + [0]

        out_channels = decoder_channels

        if center:
            self.center = CenterBlock(head_channels, head_channels, use_batchnorm=use_batchnorm)
        else:
            self.center = nn.Identity()

        # combine decoder keyword arguments
        kwargs = dict(use_batchnorm=use_batchnorm, attention_type=attention_type)
        blocks = [
            DecoderBlock(in_ch, skip_ch, out_ch, **kwargs)
            for in_ch, skip_ch, out_ch in zip(in_channels, skip_channels, out_channels)
        ]
        self.blocks = nn.ModuleList(blocks)

    def forward(self, features):

        features = features[1:]  # remove first skip with same spatial resolution
        features = features[::-1]  # reverse channels to start from head of encoder   4 3 2 1

        head = features[0]
        skips = features[1:]

        x = self.center(head)
        for i, decoder_block in enumerate(self.blocks):
            skip = skips[i] if i < len(skips) else None
            # print("decoder", x.shape, skip.shape) if i < len(skips) else print("decoder", x.shape)
            x = decoder_block(x, skip)
            #y_i = self.upsample1(y_i)
        #hypercol = torch.cat([y0,y1,y2,y3,y4], dim=1)

        return x
