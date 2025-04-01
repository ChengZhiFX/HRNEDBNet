import project_config
from Splicing.data.AbstractDataset import AbstractDataset

import os
import numpy as np
import random
from PIL import Image
import torch
from pathlib import Path

class Columbia(AbstractDataset):
    def __init__(self, crop_size, blocks: list, tamp_list: str):
        """
        :param crop_size: (H,W) or None
        :param blocks:
        :param tamp_list: EX: "Splicing/data/IMD_valid_list.txt"
        """
        super().__init__(crop_size, blocks)
        self._root_path = project_config.dataset_paths['Columbia']   # Path(r"/home/dell/jh/datasets/Columbia/")
        self.read_from_jpeg = False
        with open(project_config.project_root / tamp_list, "r") as f:
            self.tamp_list = [t.strip().split(',') for t in f.readlines()]
        

    def get_tamp(self, index, resize_mode):
        assert 0 <= index < len(self.tamp_list), f"Index {index} is not available!"
        tamp_path = self._root_path / (self.tamp_list[index][2] if self.read_from_jpeg else self.tamp_list[index][0])

        mask_path = self._root_path / self.tamp_list[index][1]
        mask = np.array(Image.open(mask_path))[:, :, 1]
        mask[mask <= 120] = 0
        mask[mask > 0] = 1

        im = Image.open(tamp_path)
        tensors = self._create_tensor(tamp_path, mask, resize_mode)
        return tensors



if __name__ == '__main__':
    pass