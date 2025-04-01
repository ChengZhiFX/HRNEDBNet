# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Written by Ke Sun (sunk@mail.ustc.edu.cn)
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import logging
import time
from pathlib import Path
from torch.nn import functional as F
from loss.loss import DiceLoss, PixelClsLoss
import numpy as np

import torch
import torch.nn as nn

class FullModel(nn.Module):
  """
  Distribute the loss on multi-gpu to reduce 
  the memory cost in the main gpu.
  You can check the following discussion.
  https://discuss.pytorch.org/t/dataparallel-imbalanced-memory-usage/22551/21
  """
  def __init__(self, model, loss):
    super(FullModel, self).__init__()
    self.model = model
    self.loss = loss
    self.dice_loss = DiceLoss()
    self.bce_loss = PixelClsLoss()

  def forward(self, inputs, labels, edges):
    # outputs = self.model(inputs)
    # # loss = self.loss(outputs, labels)
    # output = F.softmax(outputs, dim=1)[:,1,:,:]
    #
    #
    # # output = torch.squeeze(output, 1)
    # loss = self.dice_loss(output, labels)*0.3 + self.bce_loss(output, labels)*0.7
    #
    # # output = torch.sigmoid(outputs[:,0:,:,: ])
    # # output = torch.squeeze(output, 1)

    outputs, edge = self.model(inputs)  # (B, 2, H, W) 原始 logits

    # 计算 Dice Loss（直接使用第二通道）
    dice_input = outputs[:, 1, :, :]  # (B, H, W)，保留梯度
    dice_loss = self.dice_loss(torch.sigmoid(dice_input), labels)  # 二分类需用 sigmoid
    edge_loss = self.dice_loss(torch.sigmoid(edge), edges)

    # 计算 BCE Loss（使用多分类交叉熵替代）
    bce_loss = F.cross_entropy(outputs, labels.long())  # 直接处理双通道

    # 组合损失
    loss = (dice_loss + edge_loss) * 0.3 + bce_loss * 0.7

    return torch.unsqueeze(loss, 0), outputs


windows_mode = False    # 源代码是true
def get_world_size():
    if windows_mode:
        return 1
    if not torch.distributed.is_initialized():
        return 1
    return torch.distributed.get_world_size()

def get_rank():
    if windows_mode:
        return 0
    if not torch.distributed.is_initialized():
        return 0
    return torch.distributed.get_rank()

class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.initialized = False
        self.val = None
        self.avg = None
        self.sum = None
        self.count = None

    def initialize(self, val, weight):
        self.val = val
        self.avg = val
        self.sum = val * weight
        self.count = weight
        self.initialized = True

    def update(self, val, weight=1):
        if not self.initialized:
            self.initialize(val, weight)
        else:
            self.add(val, weight)

    def add(self, val, weight):
        self.val = val
        self.sum += val * weight
        self.count += weight
        self.avg = self.sum / self.count

    def value(self):
        return self.val

    def average(self):
        return self.avg

class BayarConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.minus1 = (torch.ones(self.in_channels, self.out_channels, 1) * -1.000)

        super().__init__()
        # only (kernel_size ** 2 - 1) trainable params as the center element is always -1
        self.kernel = nn.Parameter(torch.rand(self.in_channels, self.out_channels, kernel_size ** 2 - 1),
                                   requires_grad=True)
        # self.ln = LayerNorm(out_channels, eps=1e-6, data_format="channels_first")

    def bayarConstraint(self):
        self.kernel.data = self.kernel.data.div(self.kernel.data.sum(-1, keepdims=True))
        ctr = self.kernel_size ** 2 // 2
        real_kernel = torch.cat((self.kernel[:, :, :ctr], self.minus1.to(self.kernel.device), self.kernel[:, :, ctr:]), dim=2)
        real_kernel = real_kernel.reshape((self.out_channels, self.in_channels, self.kernel_size, self.kernel_size))
        return real_kernel

    def forward(self, x):
        x = F.conv2d(x, self.bayarConstraint(), stride=self.stride, padding=self.padding)
        # x= nn.functional.relu(self.ln(x))
        x = nn.functional.relu(x)
        
        return x

def create_logger(cfg, cfg_name, phase='train'):
    root_log_dir = Path(cfg.LOG_DIR)
    root_output_dir = Path(cfg.OUTPUT_DIR)
    # set up logger
    if not root_log_dir.exists():
        print('=> creating {}'.format(root_log_dir))
        root_log_dir.mkdir()

    model = cfg.MODEL.NAME
    cfg_name = os.path.basename(cfg_name).split('.')[0]

    final_LOG_dir = root_log_dir / cfg_name
    final_output_dir = root_output_dir / cfg_name

    print('=> creating {}'.format(final_LOG_dir))
    final_LOG_dir.mkdir(parents=True, exist_ok=True)

    time_str = time.strftime('%Y-%m-%d-%H-%M')
    log_file = '{}_{}_{}.log'.format(cfg_name, time_str, phase)
    final_log_file = final_LOG_dir / log_file
    head = '%(asctime)-15s %(message)s'
    logging.basicConfig(filename=str(final_log_file),
                        format=head)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    console = logging.StreamHandler()
    logging.getLogger('').addHandler(console)

    # tensorboard_log_dir = Path(cfg.LOG_DIR) / dataset / model / \
    #         (cfg_name + '_' + time_str)
    # print('=> creating {}'.format(tensorboard_log_dir))
    # tensorboard_log_dir.mkdir(parents=True, exist_ok=True)

    return logger, str(final_output_dir)+time_str

def get_confusion_matrix(label, pred, size, num_class, ignore=-1):
    """
    Calcute the confusion matrix by given label and pred
    """
    output = pred.cpu().numpy().transpose(0, 2, 3, 1)
    seg_pred = np.asarray(np.argmax(output, axis=3), dtype=np.uint8)
    seg_gt = np.asarray(
    label.cpu().numpy()[:, :size[-2], :size[-1]], dtype=np.int)

    ignore_index = seg_gt != ignore
    seg_gt = seg_gt[ignore_index]
    seg_pred = seg_pred[ignore_index]

    index = (seg_gt * num_class + seg_pred).astype('int32')
    label_count = np.bincount(index)
    confusion_matrix = np.zeros((num_class, num_class))

    for i_label in range(num_class):
        for i_pred in range(num_class):
            cur_index = i_label * num_class + i_pred
            if cur_index < len(label_count):
                confusion_matrix[i_label,
                                 i_pred] = label_count[cur_index]
    return confusion_matrix

def adjust_learning_rate(optimizer, base_lr,epoch):
    #lr = base_lr*((1-float(cur_iters)/max_iters)**power)
    lr = base_lr * (0.5 ** (epoch // 50))
    optimizer.param_groups[0]['lr'] = lr  
    return lr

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

def format_time_elapsed(start):
    seconds_elapsed = time.time() - start

    # 计算各个时间单位
    days = int(seconds_elapsed // (24 * 3600))
    remaining_seconds = seconds_elapsed % (24 * 3600)

    hours = int(remaining_seconds // 3600)
    remaining_seconds %= 3600

    minutes = int(remaining_seconds // 60)
    seconds = int(remaining_seconds % 60)

    return f"{days}day {hours:02d}h {minutes:02d}min {seconds:02d}s passed"
