import sys, os
path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..')
if path not in sys.path:
    sys.path.insert(0, path)
# 作用：将当前脚本的上级目录加入Python路径，确保项目模块可被正确导入
# 路径解析：
# __file__ 获取当前脚本的路径（如 /home/project/tools/train.py）
# os.path.dirname() 提取目录部分（/home/project/tools）
# os.path.join(..., '..') 获取上级目录（/home/project）
import argparse
import pprint
import shutil

import logging
import time
from pathlib import Path

import gc
import numpy as np

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim
from torch.utils.data.distributed import DistributedSampler
# from tensorboardX import SummaryWriter

# from functools import partial
# from lib.models.hornet import hornet_tiny_7x7, hornet_tiny_gf
from lib.models.convnextAdapt import ConvNeXt
from haer_saconcat_HRNet import get_seg_model
from lib.config import config
from lib.config import update_config
from lib.core.criterion import CrossEntropy, OhemCrossEntropy
from lib.core.function import train, validate
from lib.utils.utils import format_time_elapsed
from lib.utils.utils import create_logger, FullModel, get_rank
from function import load_pre_weights
# from dataset import TamperDetectionDataset, CustomTransform
# from torch.utils.data import DataLoader

from Splicing.data.data_core import SplicingDataset as splicing_dataset

# 命令行参数解析函数
def parse_args():
    parser = argparse.ArgumentParser(description='Train tamper network')# 创造解析器，设置程序简要描述

    parser.add_argument('--cfg',
                        help='experiment configure file name',
                        required=True,
                        type=str)# 指定YAML配置文件的路径，当需要切换不同训练配置时（如调整超参数、更换数据集），无需修改代码，只需指定不同配置文件。
    parser.add_argument("--local_rank", type=int, default=0)#当使用多GPU分布式训练时，系统自动为每个进程分配不同的 local_rank（0,1,2...）
    #单机训练自动为0
    parser.add_argument('opts',
                        help="Modify config options using the command-line",
                        default=None,
                        nargs=argparse.REMAINDER)
    # 当需要临时修改某个配置参数时，无需编辑配置文件。例如：python train.py --cfg config.yaml TRAIN.BATCH_SIZE 32 MODEL.NAME "MyModel"

    args = parser.parse_args()
    update_config(config, args)
    # 析命令行参数：
    # args = parser.parse_args()使用argparse模块解析用户在命令行输入的参数，并将结果存储在args对象中。例如，用户输入 - -lr 0.01 - -batch_size 32
    # 会被解析为args对象的属性。
    # 更新配置：
    # update_config(config, args)
    # 将解析后的命令行参数应用到配置对象（config）中。此函数通常会将args中的参数值覆盖config中的默认设置，确保命令行参数优先级更高。
    # 示例场景：
    # 假设默认配置config中学习率为0.001，用户运行程序时指定 - -lr 0.01，则update_config会将config.lr更新为0.01。
    return args


def main():
    # args = parse_args()
    args = argparse.Namespace(cfg='HRNEDBNet.yaml', local_rank=0, opts=[])
    # 手动创建一个Namespace对象，模拟通过命令行输入的参数（跳过argparse解析过程），相当于自己在控制台输入了一行指令
    update_config(config, args)
    # 将命令行参数args合并到全局配置对象config中
    # 此时config的函数完全被yaml覆盖，未在 YAML 中定义的配置项会保留 lib/default.py 中的默认值
    start_time = time.time()
    logger, final_output_dir = create_logger(config, args.cfg, 'train')

    logging.info("lr0.0001 batch 8x1GPU 22kpth ori struc")      # experiment brave desciption edit before start  
    logger.info(pprint.pformat(args))
    logger.info(config)
    # 这段代码完成了日志系统的初始化，并记录了实验的关键参数、命令行输入和完整配置，确保实验过程可复现、结果可追溯。

    # cudnn related setting
    cudnn.benchmark = config.CUDNN.BENCHMARK
    # 如果启用cuDNN会根据当前输入尺寸自动选择最快的卷积算法，加速训练，但需要固定尺寸。卷积操作是深度学习中的核心计算（如 CNN 中的卷积层），但实现卷积的方式可以有多种算法。
    # 简单而言在输入大小一定的情况下该算法会让卷积这个运算变的更快
    cudnn.deterministic = config.CUDNN.DETERMINISTIC
    # 确保结果可复现
    cudnn.enabled = config.CUDNN.ENABLED
    # 全局启用或禁用cuDNN加速。
    
    model = get_seg_model().cuda()   # 加载模型，后续可换成自己的模型
    # model = ConvNeXt()
    # model.init_weights(pretrained=config.MODEL.PRETRAINED_RGB)#加载预训练权重
    # 加载预训练权重
    pre_model = config.MODEL.PRETRAINED_RGB
    # load_pre_weights(model, pre_model)

    
    # 只是起到一个全局变量的作用
    writer_dict = {
        # 'writer': SummaryWriter(tb_log_dir),
        'train_global_steps': 0,
        'valid_global_steps': 0,
    }

    gpus = list(config.GPUS)#获取yaml文件中GPU的列表
    model = torch.nn.DataParallel(model, device_ids=gpus).cuda()#使用torch.nn.DataParalle多GPU并行，训练出的权重前缀带有module


    # prepare data 数据预处理
    crop_size = (config.TRAIN.IMAGE_SIZE[1], config.TRAIN.IMAGE_SIZE[0])
    #crop_size从yaml文件中获取，为什么是（[1], [0]）可能是出现H，W的排序问题，若 IMAGE_SIZE = [512, 1024]，则 crop_size = (1024, 512)
    if config.DATASET.DATASET == 'splicing_dataset':
        train_dataset = splicing_dataset(crop_size=crop_size, blocks=('RGB',), mode='train', read_from_jpeg=False, class_weight=[0.5,2.5])
        #train_dataset是一个数据集类，结构为Splicing/data/data_core.py文件中的splicing类定义，我们修改训练集验证机可能就需要从data.core中修改，
        #该splicing类采用平衡采样，总样本数为 最小的子数据集样本数 * 子数据集数量（例如 smallest=1869，子数据集数量为 7 → 总样本数 1869*7=13083。
        #检查config.DATASET.DATASET是否为'splicing_dataset'，如果是的话，就创建train_dataset。因此splicing其实就是个名字而已，并不代表某一类特定的篡改类型。
        #所以我们的数据集也要放在名字为splicing的文件夹中才会创建训练集
        #read_from_jpeg=False直接从原格式读取而非JPEG压缩避免伪影
        # class_weight=[0.5, 2.5]是因为在原代码中最终输出结果为双通道的，有两个概率图，每个概率图有不同的权重（0.5和2.5）然后再最终进行判断，我们的网络输出只有一个通道，不过也可以改成最后输出一个双通道
        logger.info(train_dataset.get_info())
    else:
        raise ValueError("Not supported dataset type.")

    trainloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.TRAIN.BATCH_SIZE_PER_GPU*len(gpus),
        shuffle=config.TRAIN.SHUFFLE,
        num_workers=config.WORKERS,
        pin_memory=False,
        drop_last=True)

    # validation
    valid_dataset = splicing_dataset(crop_size=crop_size, blocks=('RGB', ), mode="valid", read_from_jpeg=False)

    validloader = torch.utils.data.DataLoader(
        valid_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=config.WORKERS,
        pin_memory=False)

    # # 配置路径
    # # 训练和验证数据集目录
    # train_image_dir = r"D:\CODE\PyTorch\xiangmu\NEDB-Net-master\data\Casiav2\images"
    # train_mask_dir = r"D:\CODE\PyTorch\xiangmu\NEDB-Net-master\data\Casiav2\mask"
    # train_edge_dir = r"D:\CODE\PyTorch\xiangmu\NEDB-Net-master\data\Casiav2\edge"
    #
    # val_image_dir = r"D:\CODE\PyTorch\xiangmu\NEDB-Net-master\data\CASIA1_with_edges\CASIA 1.0 TP\all"
    # val_mask_dir = r"D:\CODE\PyTorch\xiangmu\NEDB-Net-master\data\CASIA1_with_edges\mask"
    # val_edge_dir = r"D:\CODE\PyTorch\xiangmu\NEDB-Net-master\data\CASIA1_with_edges\output_folder"
    #
    # # 数据集变换
    # transform = CustomTransform()
    #
    # # 创建数据集实例
    # train_dataset = TamperDetectionDataset(train_image_dir, train_mask_dir, train_edge_dir, transform=transform)
    # val_dataset = TamperDetectionDataset(val_image_dir, val_mask_dir, val_edge_dir, transform=transform)
    #
    # # 创建数据加载器
    # train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4)
    # val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=4)
    

    # criterion
    if config.LOSS.USE_OHEM:
        criterion = OhemCrossEntropy(ignore_label=config.TRAIN.IGNORE_LABEL,
                                     thres=config.LOSS.OHEMTHRES,
                                     min_kept=config.LOSS.OHEMKEEP,
                                     weight=train_dataset.class_weights).cuda()
    else:
        criterion = CrossEntropy(ignore_label=config.TRAIN.IGNORE_LABEL,
                                 weight=train_dataset.class_weights).cuda()
    #根据配置选择是否使用 OHEM（Online Hard Example Mining）策略的交叉熵损失，OHEM并不是交叉熵的一种，而是结合交叉熵的一种训练技巧。
    # OHEM 通过修改交叉熵损失的样本权重，间接影响模型的学习方向。强制模型关注难样本，提升对复杂案例的识别能力。使用dice损失不能直接使用OHEM，应该再config中关闭该参数
    model = FullModel(model, criterion)
    #来源于lib/utils/utils.py，模型与损失封装：将原始模型和损失函数封装为一个整体，我们替换成自己的模型修改损失就需要再该文件中修改
    
    # if 0: #config.TRAIN.RESUME:
    #     model_state_file = config.TRAIN.RESUME
    #     print('=> loading model from {}'.format(model_state_file))
    #     checkpoint = torch.load(model_state_file)
    #     model.model.load_state_dict(checkpoint['state_dict'])
    #     print("Epoch: {}".format(checkpoint['epoch']))
    # else:
    #     raise ValueError("Model file is not specified.")
    
    # optimizer
    if config.TRAIN.OPTIMIZER == 'sgd':
        optimizer = torch.optim.SGD([{'params': filter(lambda p: p.requires_grad, model.parameters()),
                                      'lr': config.TRAIN.LR}],
                                    lr=config.TRAIN.LR,
                                    momentum=config.TRAIN.MOMENTUM,
                                    weight_decay=config.TRAIN.WD,
                                    nesterov=config.TRAIN.NESTEROV,
                                    )
    elif config.TRAIN.OPTIMIZER == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=config.TRAIN.LR, betas=(0.9, 0.999), eps=1e-07, weight_decay=1e-5)
    else:
        raise ValueError('Only Support SGD & Adam optimizer')
    # 调节优化器的参数，无需过度关注，我们的代码是使用adam优化器，可以再yaml文件中写明

    epoch_iters = int(train_dataset.__len__() / config.TRAIN.BATCH_SIZE_PER_GPU / len(gpus))
    # 计算每个epoch的迭代次数 (epoch_iters)，样本总数/但GPU批次*GPU总数
    best_mIoU = 0
    last_epoch = 0    # 默认为0 断点续训需要修改  

    # Resume 加载检查点
    resume = False # config.TRAIN.RESUME
    if resume:
        model_state_file = './output/HRNEDBNet2025-03-30/best.pth.tar'
        if os.path.isfile(model_state_file):
            checkpoint = torch.load(model_state_file, map_location=lambda storage, loc: storage)
            # best_p_mIoU = checkpoint['best_p_mIoU']
            # last_epoch = checkpoint['epoch']
            model.model.module.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            logger.info("========> loaded checkpoint (epoch {})"
                        .format(checkpoint['epoch']))
        else:
            logger.info("No previous checkpoint.")
    # 用于断点续训，应该是最后找最佳循环时需要不断调试，目前应该无需太过关注，建议关闭断点继续训练的功能，在yaml文件中TRAIN.RESUME设置为false

    end_epoch = config.TRAIN.END_EPOCH + config.TRAIN.EXTRA_EPOCH
    num_iters = config.TRAIN.END_EPOCH * epoch_iters
    extra_iters = config.TRAIN.EXTRA_EPOCH * epoch_iters
    # 这里牵扯到一个额外训练次数不知道是什么，可能能在基础训练阶段结束后，调整学习率或数据增强策略，继续扩展训练，感觉设置成0就行


    for epoch in range(last_epoch, end_epoch):
        # train
        train_dataset.shuffle()  # for class-balanced sampling
        train(config, epoch, config.TRAIN.END_EPOCH,
              epoch_iters, config.TRAIN.LR, num_iters,
              trainloader, optimizer, model, writer_dict, start_time)
        #调用lib/core/function.py中的train函数

        # torch.cuda.empty_cache()
        gc.collect()  # 垃圾回收
        # time.sleep(3.0)   不过为什么要暂停一会

        # Valid
        if (epoch + 1) % 1 == 0  :
            print("Start Validating..")
            writer_dict['valid_global_steps'] = epoch
            valid_loss, avg_mIoU, avg_acc, avg_f1, avg_AP = \
                validate(validloader, model, "valid")   

            # torch.cuda.empty_cache()
            # gc.collect()
            # time.sleep(3.0)

            if avg_mIoU > best_mIoU:   # 标准是否需要修改 
                best_mIoU = avg_mIoU
                if not os.path.exists(final_output_dir):
                    os.makedirs(final_output_dir)
                torch.save({
                    'epoch': epoch + 1,
                    'best_p_mIoU': best_mIoU,
                    'state_dict': model.model.module.state_dict(),
                    'optimizer': optimizer.state_dict(),
                }, os.path.join(final_output_dir, 'best.pth.tar'))
                logger.info("best.pth.tar updated.")

            msg = '(Valid) Loss: {:.3f}, best_mIoU: {: 4.4f}, avg_mIoU: {: 4.4f}, avg_Acc: {: 4.4f}, avg_f1: {: 4.4f}, avg_AP: {: 4.4f}'.format(
                valid_loss, best_mIoU, avg_mIoU, avg_acc, avg_f1, avg_AP )
            msg += '\n' + format_time_elapsed(start_time) + ' from the beginning.'
            logging.info(msg)
           
            # logging.info("confusion_matrix:")
            # logging.info(confusion_matrix)

        else:
            logging.info("Skip validation.")

        if (epoch + 1) % 5 == 0 and epoch > 0:
            logger.info('=> saving checkpoint to {}'.format(
            os.path.join(final_output_dir, 'checkpoint_epoch_{}.pth.tar'.format(epoch + 1))))
            if not os.path.exists(final_output_dir):
                os.makedirs(final_output_dir)
            torch.save({
                'epoch': epoch + 1,
                #'best_p_mIoU': best_p_mIoU,
                'state_dict': model.model.module.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, os.path.join(final_output_dir, 'checkpoint_epoch_{}.pth.tar'.format(epoch + 1)))


if __name__ == '__main__':
    main()
