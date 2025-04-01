import cv2
import torch
import os

from sympy import false

import utils
from config import Config
from torch.nn import functional as F
import collections
import numpy as np
import random


def worker_init_fn(worker_id):
    """
    这个函数用于设置每个数据加载工作者的随机种子，以确保每个工作者在数据加载时的随机性一致性。
    :param worker_id:
    :return:
    """
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_pre_weights(model, filepath):
    """
    该函数用于加载预训练模型的权重，并将其应用于给定的模型实例。
    1.检查文件存在性：首先检查给定的权重文件路径是否存在。
    2.加载权重：如果文件存在，使用 torch.load(filepath) 加载预训练权重。
    3.处理特定模型：
      如果权重文件名中包含 "resnet"，则对权重进行过滤：
        删除全连接层的权重和偏置（fc.weight 和 fc.bias），因为这些通常在微调时会被替换。
        根据层的名称处理权重，以便将相应的层的权重复制到新的模型中。在 layer3 和 layer4 的情况下，将权重分别复制到两个新的层（可能是为了创建双分支的特征），将其余层的预训练权重相应复制到本身的模型参数
    4.更新模型权重：将处理后的预训练权重更新到模型的状态字典中。
    5.打印提示：如果文件不存在，则打印提示信息。
    :param model: NEDB-Net的模型
    :param filepath: 预训练模型的地址
    """
    if os.path.exists(filepath):
        pretrained_dict = torch.load(filepath)
        model_dict = model.state_dict()

        # 去掉 "module." 前缀
        new_state_dict = {}
        for k, v in pretrained_dict.items():
            new_key = k.replace("module.", "")
            new_state_dict[new_key] = v
        pretrained_dict = new_state_dict

        if "resnet" in filepath:
            filtered_dict = collections.OrderedDict()  # ollections.OrderedDict 是 Python 中 collections 模块提供的一个有序字典类。这里用来存放模型的参数
            del pretrained_dict['fc.weight']
            del pretrained_dict['fc.bias']

            for k, v in pretrained_dict.items():
                if k.startswith("layer3") or k.startswith("layer4"):
                    layersl = k[0:6] + "l" + k[6:]  # 预训练权重中layer3和layer4开头的变成两个分支：layer3l、layer3h和layer4l、layer4h
                    layersh = k[0:6] + "h" + k[6:]  # 预训练权重中layer3和layer4开头的变成两个分支：layer3l、layer3h和layer4l、layer4h
                    filtered_dict[layersl] = v  # 模型的参数字典，命名与预训练模型不同。除了layer3和layer4变成双分支外，命名均以module.开头。
                    filtered_dict[layersh] = v
                else:
                    filtered_dict[k] = v  # 其他层也以module.开头，只不过都是单分支了。module.layer1........
                pretrained_dict = filtered_dict  # 更新预训练权重字典

        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict, strict=False)  # 模型加载权重
    else:
        print("Weight file not found ...")


def inference(model, image):
    """
    这个函数用于对输入图像进行推理，使用给定的模型进行预测，并返回预测的掩码。
    1.设置为评估模式：通过 model.eval() 设置模型为评估模式，禁用 dropout 和 batch normalization。
    2.禁用梯度计算：使用 with torch.no_grad(): 禁用梯度计算，减少内存使用和加速推理过程。
    3.图像预处理：
      使用 cv2.resize 将输入图像调整为指定的基础尺寸（Config.base_size）。
      使用 utils.image_to_tensor 将图像转换为 PyTorch 张量，并应用均值和标准差的标准化。
    4.模型预测：调用模型的 forward 方法，得到掩码预测（mask_pred）和边缘预测（edge_pred）。
    5.上采样：使用 F.interpolate 将掩码预测的大小调整为原始图像的大小，确保输出尺寸匹配。
    6.应用 Sigmoid：对掩码预测应用 Sigmoid 函数，将其值限制在 [0, 1] 范围内。
    7.生成二值掩码：根据一个阈值（>= 0.5）将预测结果转换为二值掩码，并将其转换为长整型（long）。
    8.返回结果：将最终的掩码从 GPU 移动到 CPU，并转换为 NumPy 数组返回。
    :param model: 训练模型
    :param image: 训练图片
    :return: 返回预测掩码的Numpy数组
    """
    model.eval()
    with torch.no_grad():
        image_resize = cv2.resize(image, (Config.base_size, Config.base_size))
        image_resize = utils.image_to_tensor(image_resize, Config.mean, Config.std)

        mask_pred, edge_pred = model(image_resize)
        print("edge-shape: ", edge_pred.shape)
        print("max-edge: ", max(edge_pred.shape))

        mask_pred = F.interpolate(input=mask_pred, size=image.shape[:2], mode='bilinear',
                                  align_corners=Config.align_corners)
        mask_pred = torch.sigmoid(mask_pred)
        mask_pred = (mask_pred.squeeze(0).squeeze(0) >= 0.5).long()

        return mask_pred.cpu().numpy()


def load_pre_weights_new(model, weight_path):
    """
    加载预训练权重，兼容DataParallel模型
    """
    # 加载预训练权重
    checkpoint = torch.load(weight_path)
    model_dict = checkpoint if isinstance(checkpoint, dict) else checkpoint.state_dict()

    # 如果模型是DataParallel，需要加上或移除module前缀
    new_model_dict = {}
    for key, value in model_dict.items():
        if key.startswith("module.") and not isinstance(model, torch.nn.DataParallel):
            # 移除module前缀
            new_key = key[len("module."):]
        elif not key.startswith("module.") and isinstance(model, torch.nn.DataParallel):
            # 添加module前缀
            new_key = "module." + key
        else:
            new_key = key
        new_model_dict[new_key] = value

    # 加载权重到模型
    model.load_state_dict(new_model_dict)








