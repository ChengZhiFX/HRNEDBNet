import math
import torch
import numpy as np

def input_transform(image, mean, std):
  image = image / 255.0
  image -= mean
  image /= std
  return image


def image_to_tensor(image, mean, std):
  image = input_transform(image, mean, std)
  image = image.transpose((2, 0, 1))
  image = torch.Tensor(image)
  return image.unsqueeze(0).cuda()


def gen_distance(shape):
  k = shape
  arr = torch.zeros([k * k, k * k], requires_grad=False)
  for i in range(k):
    for j in range(k):
      for x in range(k):
        for y in range(k):
          arr[i * k + j][x * k + y] = math.sqrt((i - x) * (i - x) + (j - y) * (j - y)) + 1

  return arr


def gen_cons_conv_weight(shape):
  center = int(shape / 2)
  accumulation = 0
  for i in range(shape):
    for j in range(shape):
      if i != center or j != center:
        dis = math.sqrt((i - center) * (i - center) + (j - center) * (j - center))
        accumulation += 1 / dis

  base = 1 / accumulation
  arr = torch.zeros((shape, shape), requires_grad=False)
  for i in range(shape):
    for j in range(shape):
      if i != center or j != center:
        dis = math.sqrt((i - center) * (i - center) + (j - center) * (j - center))
        arr[i][j] = base / dis
  arr[center][center] = -1

  return arr.unsqueeze(0).unsqueeze(0).repeat(3, 3, 1, 1)
  
  
  
def calculate_metrics(pred, gt):
    """
    计算精确率、召回率、F1 分数和 IoU。
    pred: 模型预测的二值掩码 (1D 或 2D 数组)
    gt: 真实的二值掩码（ground truth） (1D 或 2D 数组)
    """
    # 检查输入是否为二值数组
    if not (np.array_equal(pred, pred.astype(bool)) and np.array_equal(gt, gt.astype(bool))):
        raise ValueError("Inputs pred and gt must be binary (0 or 1).")
    
    # Flatten the inputs
    pred = pred.flatten()
    gt = gt.flatten()
    
    # 检查输入大小是否匹配
    if pred.shape != gt.shape:
        raise ValueError("Shape of pred and gt must match.")
    
    # 计算 TP, FP, FN
    TP = np.sum((pred == 1) & (gt == 1))
    FP = np.sum((pred == 1) & (gt == 0))
    FN = np.sum((pred == 0) & (gt == 1))
    
    # 计算指标
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    iou = TP / (TP + FP + FN + 1e-8)
    
    # 返回精确率、召回率、F1 分数和 IoU
    return precision, recall, f1, iou


