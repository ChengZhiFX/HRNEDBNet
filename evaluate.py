import sys, os, gc
path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..')
if path not in sys.path:
    sys.path.insert(0, path)

import argparse
import pprint
import shutil

import logging
import time
import timeit
from pathlib import Path

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.nn import functional as F

from haer_saconcat_HRNet import get_seg_model
from lib.config import config
from lib.config import update_config
from lib.core.criterion import CrossEntropy, OhemCrossEntropy
from lib.core.function import train, validate
# from lib.utils.modelsummary import get_model_summary
from lib.utils.utils import create_logger, FullModel, get_rank
from sklearn.metrics import average_precision_score

from Splicing.data.data_core import SplicingDataset as splicing_dataset
from pathlib import Path
from project_config import dataset_paths
from PIL import Image

from lib.utils.utils import AverageMeter
from lib.utils.utils import format_time_elapsed
from lib.utils.utils import adjust_learning_rate
from lib.utils.utils import get_world_size, get_rank


def get_next_filename(test_dataset, i):
    dataset_list = test_dataset.dataset_list
    it = 0
    while True:
        if i >= len(dataset_list[it]):
            i -= len(dataset_list[it])
            it += 1
            continue
        name = dataset_list[it].get_tamp_name(i)
        relative_path = name
        name = os.path.split(name)[-1]
        return relative_path, name

def main():
    args = argparse.Namespace(cfg='HRNEDBNet.yaml', opts=[]) # 'TEST.MODEL_FILE', 'output/myTamperNet2025-03-08-22-18/best.pth.tar', 'TEST.FLIP_TEST', 'False', 'TEST.NUM_SAMPLES', '0'
    # 手动创建一个Namespace对象，模拟通过命令行输入的参数（跳过argparse解析过程），相当于自己在控制台输入了一行指令
    update_config(config, args)
    # 将命令行参数args合并到全局配置对象config中
    # 此时config的函数完全被yaml覆盖，未在 YAML 中定义的配置项会保留 lib/default.py 中的默认值
    start_time = time.time()
    logger, final_output_dir = create_logger(config, args.cfg, 'evaluate')
    logger.info(pprint.pformat(args))
    logger.info(config)
    # 这段代码完成了日志系统的初始化，并记录了实验的关键参数、命令行输入和完整配置，确保实验过程可复现、结果可追溯。

    # cudnn related setting
    cudnn.benchmark = config.CUDNN.BENCHMARK
    cudnn.deterministic = config.CUDNN.DETERMINISTIC
    cudnn.enabled = config.CUDNN.ENABLED

    crop_size = (config.TEST.IMAGE_SIZE[1], config.TEST.IMAGE_SIZE[0])
    resize_mode = 'scaling' # 或许可以自动识别尺寸并判别，将尺寸足够小的进行crop，将尺寸足够大的进行scaling？
    test_dataset = splicing_dataset(crop_size=crop_size, blocks=('RGB', ), mode=config.TEST.MODE_NAME, read_from_jpeg=False, resize_mode=resize_mode)  # arbitray的话就只是加载图推理 不能评价
    logging.info(test_dataset.get_info())

    testloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,  # must be 1 to handle arbitrary input sizes
        shuffle=False,  # must be False to get accurate filename
        num_workers=1,
        pin_memory=False)

    # criterion
    if config.LOSS.USE_OHEM:
        criterion = OhemCrossEntropy(ignore_label=config.TRAIN.IGNORE_LABEL,
                                     thres=config.LOSS.OHEMTHRES,
                                     min_kept=config.LOSS.OHEMKEEP,
                                     weight=test_dataset.class_weights).cuda()
    else:
        criterion = CrossEntropy(ignore_label=config.TRAIN.IGNORE_LABEL,
                                 weight=test_dataset.class_weights)
        criterion.cuda()

    model = get_seg_model().cuda()   # 加载模型，后续可换成自己的模型
    if config.TEST.MODEL_FILE:
        model_state_file = config.TEST.MODEL_FILE
    else:
        raise ValueError("Model file is not specified.")
    logging.info('=> loading model from {}'.format(model_state_file))
    model = FullModel(model, criterion)
    checkpoint = torch.load(model_state_file)
    model.model.load_state_dict(checkpoint['state_dict'])
    logging.info("Epoch of checkPoint: {}".format(checkpoint['epoch']))

    gpus = list(config.GPUS)
    model = nn.DataParallel(model, device_ids=gpus).cuda()

    dataset_paths['SAVE_PRED'].mkdir(parents=True, exist_ok=True)

    model.eval()

    avg_acc = AverageMeter()
    avg_p_acc = AverageMeter()
    avg_mIoU = AverageMeter()
    avg_p_mIoU = AverageMeter()
    avg_F1 = AverageMeter()
    avg_p_F1 = AverageMeter()
    avg_AP = AverageMeter()
    avg_p_AP = AverageMeter()

    with torch.no_grad():
        if config.TEST.NEED_RESULT:
            folder_name = "output_pred/" + config.TEST.MODE_NAME + '/' # auto create new folder before test
            if os.path.exists(folder_name):
                shutil.rmtree(folder_name)
            os.makedirs(folder_name)
        for index, (image, label) in enumerate(tqdm(testloader)):
            image = image.cuda()
            label = label.float().cuda()
            
            _, pred = model(image, label)
            method = 2 # 1 for softmax; 2 for sigmoid; 3 for only one output-channel
            if method == 1:
                pred = torch.squeeze(pred, 0)
                pred = F.softmax(pred, dim=0)[1] 
            elif method ==2:
                pred = torch.sigmoid(pred[:,1:,:,: ])
                pred = torch.squeeze(pred, 0)
                pred = torch.squeeze(pred, 0)
            elif method == 3:
                pred = torch.sigmoid(pred[:,0:,:,: ])
                pred = torch.squeeze(pred, 0)
                pred = torch.squeeze(pred, 0)

            pred_np = pred.cpu().numpy()

            # 是否保存出推理的结果 ___________________________________________________________________________
            if config.TEST.NEED_RESULT:
                image_relative_path, imageName = get_next_filename(test_dataset, index)
                image_path = os.path.join(dataset_paths[config.TEST.MODE_NAME], image_relative_path)
                original_width, original_height = Image.open(image_path).size  # 获取原始尺寸
                if resize_mode == 'crop':
                    # 将预测结果转为PIL图像（当前是crop_size）
                    pred_img = Image.fromarray(np.uint8(pred_np * 255))  # (H_crop, W_crop)

                    # 创建一个新的空白图像（原始尺寸），默认填充0（背景）
                    final_pred = Image.new("L", (original_width, original_height), 0)

                    # 将预测结果贴在左上角（不缩放，直接裁剪）
                    final_pred.paste(pred_img, (0, 0))  # 左上角对齐
                    final_pred.save(folder_name + imageName.split('.')[0] + "_pred.png")

                elif resize_mode == 'scaling':
                    # 将预测结果转换为PIL图像
                    pred_image = Image.fromarray(np.uint8(pred_np*255))
                    # 调整回原始尺寸
                    resized_image = pred_image.resize((original_width, original_height), Image.BILINEAR)
                    resized_image.save(folder_name+imageName.split('.')[0]+"_pred.png")

                else:
                    raise ValueError("Invalid resize_mode: {}".format(resize_mode))

            pred_r = pred_np.ravel()  
            label_r = label.cpu().numpy().squeeze(axis=0).ravel()

            pred_r = pred_r[label_r != -1]
            label_r = label_r[label_r != -1]
            bin_pred = (pred_r >= 0.5).astype(np.float64)
            correct = (bin_pred == label_r).astype(np.float64)
            incorrect = (bin_pred != label_r).astype(np.float64)

            TP = np.count_nonzero(correct[label_r == 1])
            TN = np.count_nonzero(correct[label_r == 0])
            FP = np.count_nonzero(incorrect[label_r == 0])
            FN = np.count_nonzero(incorrect[label_r == 1])

            mean_IoU = 0.5 * (TP / np.maximum(1.0, TP + FP + FN)) + 0.5 * (TN / np.maximum(1.0, FP + TN + FN))
            avg_mIoU.update(mean_IoU)
            p_mIoU = 0.5 * (FN / np.maximum(1.0, FN + TP + TN)) + 0.5 * (FP / np.maximum(1.0, FP + TP + TN))
            avg_p_mIoU.update(np.maximum(mean_IoU, p_mIoU))
            acc = (TP+TN)/(TP+TN+FP+FN)
            avg_acc.update(acc)
            p_acc = np.maximum(acc, (FP+FN)/(TP+TN+FP+FN))
            avg_p_acc.update(p_acc)
            F1 = (2*TP) / np.maximum(1.0, 2*TP+FN+FP)
            avg_F1.update(F1)
            p_f1 = (2*FN) / np.maximum(1.0, 2*FN+TP+TN)
            avg_p_F1.update(np.maximum(F1, p_f1))

            AP = average_precision_score(label_r, pred_r)
            avg_AP.update(AP)
            p_AP = average_precision_score(label_r, 1-pred_r)
            avg_p_AP.update(np.maximum(AP, p_AP))

            del pred
            torch.cuda.empty_cache()
            gc.collect()

    results = '(Eval) avg_Acc: {:4.4f}, avg_p_acc: {:4.4f}, avg_mIoU: {:4.4f}, avg_p_mIoU: {:4.4f}, avg_f1: {:4.4f}, avg_p_F1: {:4.4f}, avg_AP: {:4.4f}, avg_p_AP: {:4.4f}\n'.format(
        round(avg_acc.average(), 4),
        round(avg_p_acc.average(), 4),
        round(avg_mIoU.average(), 4),
        round(avg_p_mIoU.average(), 4),
        round(avg_F1.average(), 4),
        round(avg_p_F1.average(), 4),
        round(avg_AP.average(), 4),
        round(avg_p_AP.average(), 4)) + 'Uptime: ' + format_time_elapsed(start_time)
    logging.info(results)

if __name__ == '__main__':
    main()
