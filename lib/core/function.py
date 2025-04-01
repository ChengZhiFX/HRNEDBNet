# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Written by Ke Sun (sunk@mail.ustc.edu.cn)
# ------------------------------------------------------------------------------
"""
Modified by Myung-Joon Kwon
mjkwon2021@gmail.com
July 14, 2020
"""

import logging
import os
import time

import numpy as np
from tqdm import tqdm
import os

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn import functional as F

from sklearn.metrics import average_precision_score
from lib.utils.utils import AverageMeter
from lib.utils.utils import get_confusion_matrix
from lib.utils.utils import adjust_learning_rate
from lib.utils.utils import get_world_size, get_rank



def reduce_tensor(inp):
    """
    Reduce the loss from all processes so that 
    process with rank 0 has the averaged results.
    """
    world_size = get_world_size()
    if world_size < 2:
        return inp
    with torch.no_grad():
        reduced_inp = inp
        dist.reduce(reduced_inp, dst=0)
    return reduced_inp

def train(config, epoch, num_epoch, epoch_iters, base_lr, num_iters,
          trainloader, optimizer, model, writer_dict, final_output_dir):
    # 迭代次数是用来计算学习率的
    # Training
    model.train()
    batch_time = AverageMeter()
    ave_loss = AverageMeter()
    tic = time.time()
    cur_iters = epoch*epoch_iters
    # writer = writer_dict['writer']
    global_steps = writer_dict['train_global_steps']
    world_size = get_world_size()

    for i_iter, (images, mask, edges) in enumerate(trainloader):
        # images, labels, _ = batch
        images = images.cuda()
        mask = mask.float().cuda() # 用于交叉熵用long()
        edges = edges.float().cuda()

        losses, _ = model(images, mask, edges)  # _ : output of the model (see utils.py)
        loss = losses.mean()

        reduced_loss = reduce_tensor(loss)

        model.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - tic)
        tic = time.time()

        # update average loss
        ave_loss.update(reduced_loss.item())

        lr = adjust_learning_rate(optimizer, base_lr, epoch)

        if i_iter % config.PRINT_FREQ == 0:
            print_loss = ave_loss.average() / world_size
            msg = 'Epoch: [{}/{}] Iter:[{}/{}], Time: {:.2f}, ' \
                  'lr: {:.6f}, Loss: {:.6f}' .format(
                      epoch, num_epoch, i_iter, epoch_iters, 
                      batch_time.average(), lr, print_loss)
            logging.info(msg)
            
            # writer.add_scalar('train_loss', print_loss, global_steps)
            global_steps += 1
            writer_dict['train_global_steps'] = global_steps

def validate(testloader, model, valid_set="valid"):
    
    world_size = get_world_size()
    model.eval()

    ave_loss = AverageMeter()
    avg_acc = AverageMeter()
    # avg_p_acc = AverageMeter()
    avg_mIoU = AverageMeter()
    # avg_p_mIoU = AverageMeter()
    avg_F1 = AverageMeter()
    # avg_p_F1 = AverageMeter()
    avg_AP = AverageMeter()
    # avg_p_AP = AverageMeter()

    with torch.no_grad():
        for _, (image, label, edges) in enumerate(tqdm(testloader)):
            # size = label.size()
            image = image.cuda()
            label = label.float().cuda()

            losses, pred = model(image, label)
            # pred = torch.squeeze(pred, 0)
            pred = torch.sigmoid(pred)

            pred = pred[:, 1, :, :]
            # pred = torch.squeeze(pred, 0)

            # pred = torch.sigmoid(pred)
            # pred = torch.squeeze(pred, 0)
            pred_r = pred.cpu().numpy().ravel()  
            label_r = label.cpu().numpy().ravel()

            pred_r = pred_r[label_r != -1]
            label_r = label_r[label_r != -1]
            bin_pred = (pred_r >= 0.5).astype(np.float64)
            correct = (bin_pred == label_r).astype(np.float64)
            incorrect = (bin_pred != label_r).astype(np.float64)

            TP = np.count_nonzero(correct[label_r == 1])
            TN = np.count_nonzero(correct[label_r == 0])
            FP = np.count_nonzero(incorrect[label_r == 0])
            FN = np.count_nonzero(incorrect[label_r == 1])

            loss = losses.mean()
            reduced_loss = reduce_tensor(loss)
            ave_loss.update(reduced_loss.item())

            mean_IoU = 0.5 * (TP / np.maximum(1.0, TP + FP + FN)) + 0.5 * (TN / np.maximum(1.0, FP + TN + FN))
            avg_mIoU.update(mean_IoU)
            # p_mIoU = 0.5 * (FN / np.maximum(1.0, FN + TP + TN)) + 0.5 * (FP / np.maximum(1.0, FP + TP + TN))
            # avg_p_mIoU.update(np.maximum(mean_IoU, p_mIoU))
            acc = (TP + TN) / (TP + TN + FP + FN)
            avg_acc.update(acc)
            # p_acc = np.maximum(acc, (FP + FN) / (TP + TN + FP + FN))
            # avg_p_acc.update(p_acc)
            F1 = (2 * TP) / np.maximum(1.0, 2 * TP + FN + FP)
            avg_F1.update(F1)
            # p_f1 = (2 * FN) / np.maximum(1.0, 2 * FN + TP + TN)
            # avg_p_F1.update(np.maximum(F1, p_f1))
            AP = average_precision_score(label_r, pred_r)
            avg_AP.update(AP)
            # p_AP = average_precision_score(label_r, 1 - pred_r)
            # avg_p_AP.update(np.maximum(AP, p_AP))

            del pred
            torch.cuda.empty_cache()

    print_loss = ave_loss.average()/world_size

    return print_loss, avg_mIoU.average(), avg_acc.average(), avg_F1.average(), avg_AP.average()

