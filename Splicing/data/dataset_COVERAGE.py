import project_config
from Splicing.data.AbstractDataset import AbstractDataset

import os
import numpy as np
from PIL import Image
from pathlib import Path

class COVERAGE(AbstractDataset):
    def __init__(self, crop_size, blocks: list, tamp_list: str, read_from_jpeg=False):
        """
        :param crop_size: (H,W) or None
        :param blocks:
        :param tamp_list: EX: "Splicing/data/COVERAGE_tamp.txt"
        :param read_from_jpeg: F=from original extension, T=from jpeg compressed image
        """
        super().__init__(crop_size, blocks)
        self._root_path = project_config.dataset_paths['COVERAGE']

        with open(project_config.project_root / tamp_list, "r") as f:
            self.tamp_list = [t.strip().split(',') for t in f.readlines()]
        self.read_from_jpeg = read_from_jpeg

    def get_tamp(self, index, resize_mode):
        assert 0 <= index < len(self.tamp_list), f"Index {index} is not available!"
        tamp_path = self._root_path / (self.tamp_list[index][2] if self.read_from_jpeg else self.tamp_list[index][0])

        mask_path = self._root_path / self.tamp_list[index][1]
        if self.tamp_list[index][1] == 'None':
            mask = None
        else:
            mask = np.array(Image.open(mask_path).convert("L"))  # 读取灰度图像
            mask[mask > 0] = 1

        im = Image.open(tamp_path)
        if im.format != "JPEG":
            temp_jpg = f"____temp_{index:04d}.jpg"
            Image.open(tamp_path).convert('RGB').save(temp_jpg, quality=100, subsampling=0)
            tensors = self._create_tensor(tamp_path, mask, edge=None, resize_mode=resize_mode)
            os.remove(temp_jpg)
        else:
            tensors = self._create_tensor(tamp_path, mask, edge=None, resize_mode=resize_mode)
        return tensors

    def get_qtable(self, index):
        assert 0 <= index < len(self.tamp_list), f"Index {index} is not available!"
        tamp_path = self._root_path / self.tamp_list[index][0]
        if not str(tamp_path).lower().endswith('.jpg'):
            return None
        DCT_coef, qtables = self._get_jpeg_info(tamp_path)
        Y_qtable = qtables[0]
        return Y_qtable


if __name__ == '__main__':
    pass