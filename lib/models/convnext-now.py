# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


from functools import partial
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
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
        comb_features = (6, 192, 384, 768,1536)
        # self.uperdecoder1 = UnetDecoder(encoder_channels=feature_channels, n_blocks=4, decoder_channels=(512,256,128,64), attention_type=None)
        # self.uperdecoder2 = UnetDecoder(encoder_channels=feature_channels, n_blocks=4, decoder_channels=(512,256,128,64), attention_type=None)
        self.uperdecoder = UnetDecoder(encoder_channels=comb_features, n_blocks=4, decoder_channels=(512,256,128,64), attention_type="cbam")
        # self.cls_seg = nn.Sequential(nn.Conv2d(256, 2, kernel_size=3, padding=1),)
        self.segmentation_head = nn.Sequential(nn.Conv2d(64, 16, kernel_size=3, padding=3 // 2), nn.Conv2d(16, 2, kernel_size=3, padding=3 // 2))
        self.bayar_layers = nn.ModuleList()
        for i in range(0, 4):
            self.bayar_layers.append(BayarConv2d(feature_channels[i+1], feature_channels[i+1], padding=2))
        self.fuse = CbamModule(channels=64)  # 
        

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
                model_dict.update(loaded_dict)
                self.load_state_dict(model_dict)
            else:
                print('=> Cannot load pretrained RGB')
            # load_checkpoint(self, pretrained, strict=False, logger=logger)
        elif pretrained is None:
            self.apply(_init_weights)
        else:
            raise TypeError('pretrained must be a str or None')

    # 原方案的推理过程
    # def forward_features(self, x):
    #     outs = []
        
    #     for i in range(4):
    #         x = self.downsample_layers[i](x)
    #         x = self.stages[i](x)   # 3393
    #         if i in self.out_indices:
    #             norm_layer = getattr(self, f'norm{i}')  # 返回self的属性值
    #             x_out = norm_layer(x)                   # layerNorm和全连接
    #             outs.append(x_out)

    #     return tuple(outs)

    # def forward(self, x):
    #     h, w = x.shape[2], x.shape[3] 
    #     x = self.forward_features(x)  # B C H W   4 96 75 100    4 192 37 50  4 382 18 25     4 768  9 12
    #     x = self.uperdecoder(x)
    #     x = nn.functional.interpolate(x, size=(h, w), mode='bilinear', align_corners=True)
    #     x = self.cls_seg(x)
    #     return x  

    def forward(self, x):
        h, w = x.shape[2], x.shape[3] 
        rgb_features = []
        bayar_features = []
        rgb_features.append(x)
        bayar_features.append(x)
        # x_b = self.bayar(x)
        # x = torch.cat((x, x_b), dim=1)
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            rgb_features.append(x)
            # print(x.shape)
        for i in range(4):
            bayar_features.append(self.bayar_layers[i](rgb_features[i+1]))
        features = []
        for i in range(5):
            features.append(torch.cat((rgb_features[i], bayar_features[i]), dim=1))
        masks = self.uperdecoder(features)
        
        # rgb_decoderOutput = self.uperdecoder1(rgb_features)     # 16 64 150 200
        # bayar_decoder_output = self.uperdecoder2(bayar_features)
        # masks = torch.cat((rgb_decoderOutput, bayar_decoder_output), dim=1)

        # fuse_features = self.fuse(masks)
        masks = self.segmentation_head(masks)  # 64 --> 2
        masks = F.interpolate(masks, [h,w], mode='bilinear', align_corners=False)
        return masks      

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

# class PPM(nn.ModuleList):
#     def __init__(self, pool_sizes, in_channels, out_channels):
#         super(PPM, self).__init__()
#         self.pool_sizes = pool_sizes
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         for pool_size in pool_sizes:
#             self.append(
#                 nn.Sequential(
#                     nn.AdaptiveMaxPool2d(pool_size),
#                     nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1),
#                 )
#             )     
            
#     def forward(self, x):
#         out_puts = []
#         for ppm in self:
#             ppm_out = nn.functional.interpolate(ppm(x), size=(x.size(2), x.size(3)), mode='bilinear', align_corners=True)
#             out_puts.append(ppm_out)
#         return out_puts
  
# class PPMHEAD(nn.Module):
#     def __init__(self, in_channels, out_channels, pool_sizes = [1, 2, 3, 6],num_classes=31):
#         super(PPMHEAD, self).__init__()
#         self.pool_sizes = pool_sizes
#         self.num_classes = num_classes
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.psp_modules = PPM(self.pool_sizes, self.in_channels, self.out_channels)
#         self.final = nn.Sequential(
#             nn.Conv2d(self.in_channels + len(self.pool_sizes)*self.out_channels, self.out_channels, kernel_size=1),
#             nn.BatchNorm2d(self.out_channels),
#             nn.ReLU(),
#         )
        
#     def forward(self, x):
#         out = self.psp_modules(x)
#         out.append(x)
#         out = torch.cat(out, 1)
#         out = self.final(out)
#         return out

# class FPNHEAD(nn.Module):
    # def __init__(self, channels=768, out_channels=256):
    #     super(FPNHEAD, self).__init__()
    #     self.PPMHead = PPMHEAD(in_channels=channels, out_channels=out_channels)
        
    #     self.Conv_fuse1 = nn.Sequential(
    #         nn.Conv2d(channels//2, out_channels, 1),
    #         nn.BatchNorm2d(out_channels),
    #         nn.ReLU()
    #     )
    #     self.Conv_fuse1_ = nn.Sequential(
    #         nn.Conv2d(out_channels, out_channels, 1),
    #         nn.BatchNorm2d(out_channels),
    #         nn.ReLU()
    #     )
    #     self.Conv_fuse2 = nn.Sequential(
    #         nn.Conv2d(channels//4, out_channels, 1),
    #         nn.BatchNorm2d(out_channels),
    #         nn.ReLU()
    #     )    
    #     self.Conv_fuse2_ = nn.Sequential(
    #         nn.Conv2d(out_channels, out_channels, 1),
    #         nn.BatchNorm2d(out_channels),
    #         nn.ReLU()
    #     )
        
    #     self.Conv_fuse3 = nn.Sequential(
    #         nn.Conv2d(channels//8, out_channels, 1),
    #         nn.BatchNorm2d(out_channels),
    #         nn.ReLU()
    #     ) 
    #     self.Conv_fuse3_ = nn.Sequential(
    #         nn.Conv2d(out_channels, out_channels, 1),
    #         nn.BatchNorm2d(out_channels),
    #         nn.ReLU()
    #     )
    
    #     self.fuse_all = nn.Sequential(
    #         nn.Conv2d(out_channels*4, out_channels, 1),
    #         nn.BatchNorm2d(out_channels),
    #         nn.ReLU()
    #     )
        
    #     self.conv_x1 = nn.Conv2d(out_channels, out_channels, 1)
 
    # def forward(self, input_fpn):
    #     # b, 512, 7, 7
    #     x1 = self.PPMHead(input_fpn[-1])
 
    #     x = nn.functional.interpolate(x1, size=(input_fpn[-2].size(2), input_fpn[-2].size(3)), mode='bilinear', align_corners=True)
    #     x = self.conv_x1(x) + self.Conv_fuse1(input_fpn[-2])
    #     x2 = self.Conv_fuse1_(x)
        
    #     x = nn.functional.interpolate(x2, size=(input_fpn[-3].size(2), input_fpn[-3].size(3)), mode='bilinear', align_corners=True)
    #     x = x + self.Conv_fuse2(input_fpn[-3])
    #     x3 = self.Conv_fuse2_(x)  
 
    #     x = nn.functional.interpolate(x3, size=(input_fpn[-4].size(2), input_fpn[-4].size(3)),mode='bilinear', align_corners=True)
    #     x = x + self.Conv_fuse3(input_fpn[-4])
    #     x4 = self.Conv_fuse3_(x)
 
    #     x1 = F.interpolate(x1, x4.size()[-2:],mode='bilinear', align_corners=True)
    #     x2 = F.interpolate(x2, x4.size()[-2:],mode='bilinear', align_corners=True)
    #     x3 = F.interpolate(x3, x4.size()[-2:],mode='bilinear', align_corners=True)
 
    #     x = self.fuse_all(torch.cat([x1, x2, x3, x4], 1))
        
    #     return x   # 256 75 100 那不还差一点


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

# UnetDecoder(encoder_channels=(3,  96, 192, 384, 768), n_blocks=4, decoder_channels=(512,256,128,64), attention_type=None)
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



