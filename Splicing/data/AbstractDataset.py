"""
Created by Myung-Joon Kwon
mjkwon2021@gmail.com
July 7, 2020
"""
from abc import ABC, abstractmethod
from PIL import Image, JpegImagePlugin
import numpy as np
import math
# import jpegio  # See https://github.com/dwgoon/jpegio/blob/master/examples/jpegio_tutorial.ipynb
# import torch_dct as dct
import torch
import random
import cv2


class AbstractDataset(ABC):
    YCbCr2RGB = torch.tensor([[1, 0, 1.402], [1, -0.34414, -.71414], [1, 1.772, 0]], dtype=torch.float64)

    def __init__(self, crop_size, blocks: list):
        """
        :param crop_size: (H, W) or None. H and W must be the multiple of 8 if grid_crop==True.
        :param grid_crop: T: crop within 8x8 grid. F: crop anywhere.
        :param blocks: 'RGB', 'rawRGB', 'DCTcoef', 'DCTvol, 'qtable'
        """
        self._crop_size = crop_size
        for block in blocks:
            assert block in ['RGB', 'DCTcoef', 'DCTvol', 'qtable']
        self._blocks = blocks
        self.tamp_list = None

    def _create_tensor(self, im_path, mask, edge, resize_mode='crop'):
        ignore_index = -1

        img_RGB = np.array(Image.open(im_path).convert("RGB"))

        h, w = img_RGB.shape[0], img_RGB.shape[1]
        
        if mask is None:
            mask = np.zeros((h, w))
        if h != mask.shape[0] or w != mask.shape[1]:
            print("mask error:", im_path)

        # 检查edge尺寸（如果存在）
        if edge is not None:
            if h != edge.shape[0] or w != edge.shape[1]:
                print("edge error:", im_path)
            edge = np.array(edge)  # 确保edge是numpy数组

        crop_size = self._crop_size

        if crop_size is not None:
            if resize_mode == 'crop':
                # Pad if crop_size is larger than image size
                if h < crop_size[0] or w < crop_size[1]:
                    # pad img_RGB
                    temp = np.full((max(h, crop_size[0]), max(w, crop_size[1]), 3), 127.5)
                    temp[:img_RGB.shape[0], :img_RGB.shape[1], :] = img_RGB
                    img_RGB = temp

                    # pad mask
                    temp = np.full((max(h, crop_size[0]), max(w, crop_size[1])), ignore_index)  # pad with ignore_index(-1)
                    temp[:mask.shape[0], :mask.shape[1]] = mask
                    mask = temp

                    # 填充edge（如果存在）
                    if edge is not None:
                        temp = np.full((max(h, crop_size[0]), max(w, crop_size[1])), 0)  # 边缘填充0
                        temp[:edge.shape[0], :edge.shape[1]] = edge
                        edge = temp

                # Determine where to crop
                s_r = random.randint(0, max(h - crop_size[0], 0))
                s_c = random.randint(0, max(w - crop_size[1], 0))

                # crop img_RGB
                img_RGB = img_RGB[s_r:s_r+crop_size[0], s_c:s_c+crop_size[1], :]

                # crop mask
                mask = mask[s_r:s_r + crop_size[0], s_c:s_c + crop_size[1]]

                if edge is not None:
                    edge = edge[s_r:s_r + crop_size[0], s_c:s_c + crop_size[1]]

            elif resize_mode == 'scaling':
                # Convert numpy arrays to PIL Images
                pil_img = Image.fromarray(img_RGB.astype('uint8'))
                pil_mask = Image.fromarray(mask.astype('int32'))  # Assuming mask is integer labels

                # Resize
                pil_img = pil_img.resize((crop_size[1], crop_size[0]), Image.NEAREST)
                pil_mask = pil_mask.resize((crop_size[1], crop_size[0]), Image.NEAREST)

                # Convert back to numpy
                img_RGB = np.array(pil_img)
                mask = np.array(pil_mask)

            else:
                raise ValueError("Invalid resize_mode: {}".format(resize_mode))
            # crop edge


        # handle 'RGB'
        if 'RGB' in self._blocks:
            t_RGB = (torch.tensor(img_RGB.transpose(2,0,1), dtype=torch.float)-127.5)/127.5  # final  ->[-1 1]

        # create tensor
        # img_block = []
        # for i in range(len(self._blocks)):
        #     if self._blocks[i] == 'RGB':
        #         img_block.append(t_RGB)
        #     else:
        #         raise KeyError("We cannot reach here. Something is wrong.")

        # final tensor

        # 处理edge张量（如果存在）
        if edge is not None:
            t_edge = torch.tensor(edge, dtype=torch.float)  # 假设edge是二值图（0或1）
            return t_RGB, torch.tensor(mask, dtype=torch.long), t_edge
        else:
            return t_RGB, torch.tensor(mask, dtype=torch.long)  # RBG MASK

    @abstractmethod
    def get_tamp(self, index, resize_mode):
        pass

    def get_tamp_name(self, index):
        item = self.tamp_list[index]
        if isinstance(item, list):
            return item[0]
        else:
            return item

    def get_PIL_Image(self, index):
        file = self.tamp_list[index][0]
        im = Image.fromarray(cv2.cvtColor(cv2.imread(str(self._root_path / file)), cv2.COLOR_BGR2RGB))
        return im

    def __len__(self):
        return len(self.tamp_list)

