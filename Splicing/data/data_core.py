import torch
from torch.utils.data import Dataset
import random

from Splicing.data.dataset_FantasticReality import FantasticReality
from Splicing.data.dataset_IMD2020 import IMD2020
from Splicing.data.dataset_CASIA import CASIA
from Splicing.data.dataset_CASIAv1 import CASIAv1
from Splicing.data.dataset_tampCOCO import tampCOCO
from Splicing.data.dataset_NIST import NIST
from Splicing.data.dataset_Columbia import Columbia
from Splicing.data.dataset_DSO import DSO
# from Splicing.data.dataset_Carvalho import Carvalho
# from Splicing.data.dataset_compRAISE import compRAISE
from Splicing.data.dataset_COVERAGE import COVERAGE
# from Splicing.data.dataset_CoMoFoD import CoMoFoD
# from Splicing.data.dataset_GRIP import GRIP
from Splicing.data.dataset_arbitrary import arbitrary

class SplicingDataset(Dataset):
    def __init__(self, crop_size, blocks=('RGB',), mode="train", read_from_jpeg=False, class_weight=None, resize_mode='crop'):
        self.dataset_list = []
        if mode == "train":
            # self.dataset_list.append(FantasticReality(crop_size, grid_crop, blocks, DCT_channels, "Splicing/data/FR_train_list.txt"))
            # self.dataset_list.append(FantasticReality(crop_size, grid_crop, blocks, DCT_channels, "Splicing/data/FR_auth_train_list.txt", is_auth_list=True))
            # self.dataset_list.append(IMD2020(crop_size, blocks, "Splicing/data/IMD_train_list.txt", read_from_jpeg=read_from_jpeg))   # 1869
            self.dataset_list.append(CASIA(crop_size, blocks, "Splicing/data/CASIA_v2_train_with_edges_list.txt", read_from_jpeg=read_from_jpeg))  # 4706
            # self.dataset_list.append(CASIA(crop_size, blocks, "Splicing/data/CASIA_v2_auth_train_list.txt", read_from_jpeg=read_from_jpeg))  # 7091
            # self.dataset_list.append(tampCOCO(crop_size, blocks, "Splicing/data/my_cm_COCO_train_list.txt"))   # 20000
            # self.dataset_list.append(tampCOCO(crop_size, blocks, "Splicing/data/my_sp_COCO_train_list.txt"))   # 20000
            self.dataset_list.append(tampCOCO(crop_size, blocks, "Splicing/data/cm_COCO_train_with_edges_list.txt"))
            self.dataset_list.append(tampCOCO(crop_size, blocks, "Splicing/data/sp_COCO_train_with_edges_list.txt"))
            #  bcm_COCO (=CM RAISE), bcmc_COCO (=CM-JPEG RAISE)
            self.dataset_list.append(tampCOCO(crop_size, blocks, "Splicing/data/bcm_COCO_train_with_edges_list.txt"))
            self.dataset_list.append(tampCOCO(crop_size, blocks, "Splicing/data/bcmc_COCO_train_with_edges_list.txt"))
        elif mode == "valid":
            # self.dataset_list.append(FantasticReality(crop_size, grid_crop, blocks, DCT_channels, "Splicing/data/FR_valid_list.txt"))
            # self.dataset_list.append(FantasticReality(crop_size, grid_crop, blocks, DCT_channels, "Splicing/data/FR_auth_valid_list.txt", is_auth_list=True))
            # self.dataset_list.append(IMD2020(crop_size, grid_crop, blocks, DCT_channels, "Splicing/data/IMD_valid_list.txt", read_from_jpeg=read_from_jpeg))
            # self.dataset_list.append(CASIA(crop_size, blocks, "Splicing/data/CASIA_v2_valid_list.txt", read_from_jpeg=read_from_jpeg))
            # self.dataset_list.append(CASIA(crop_size, blocks, "Splicing/data/CASIA_v2_auth_valid_list.txt", read_from_jpeg=read_from_jpeg))
            self.dataset_list.append(CASIAv1(crop_size, blocks, "Splicing/data/CASIA_v1_tamp_list.txt", read_from_jpeg=read_from_jpeg))
            # self.dataset_list.append(tampCOCO(crop_size, blocks, "Splicing/data/cm_COCO_valid_list.txt"))
            # self.dataset_list.append(tampCOCO(crop_size, blocks, "Splicing/data/sp_COCO_valid_list.txt"))
        elif mode == "Columbia":
            self.dataset_list.append(Columbia(crop_size, blocks, "Splicing/data/Columbia_list.txt"))
        elif mode == "COVERAGE":
            self.dataset_list.append(COVERAGE(crop_size, blocks, "Splicing/data/COVERAGE_tamp.txt"))
            self.dataset_list.append(COVERAGE(crop_size, blocks, "Splicing/data/COVERAGE_auth.txt"))
        elif mode == "NIST16":
            self.dataset_list.append(NIST(crop_size, blocks, "Splicing/data/nist16_tamp.txt"))
        elif mode == "CASIAv1":
            self.dataset_list.append(CASIAv1(crop_size, blocks, "Splicing/data/CASIA_v1_tamp_list.txt", read_from_jpeg=read_from_jpeg))
        elif mode == "CASIAv2":
            self.dataset_list.append(CASIA(crop_size, blocks, "Splicing/data/CASIA_v2_auth_test_list.txt", read_from_jpeg=read_from_jpeg))
        elif mode == "DSO":
            self.dataset_list.append(DSO(crop_size, blocks, "Splicing/data/DSO_test_list.txt"))
        elif mode == "tampCOCO":
            self.dataset_list.append(tampCOCO(crop_size, blocks, "Splicing/data/cm_COCO_test_list.txt"))
            self.dataset_list.append(tampCOCO(crop_size, blocks, "Splicing/data/sp_COCO_test_list.txt"))
        elif mode == "arbitrary":
            self.dataset_list.append(arbitrary(crop_size, blocks, "./input/*", read_from_jpeg=read_from_jpeg))
        else:
            raise KeyError("Invalid mode: " + mode)
        if class_weight is None:
            self.class_weights = torch.FloatTensor([1.0, 1.0])
        else:
            self.class_weights = torch.FloatTensor(class_weight)
        self.crop_size = crop_size
        self.blocks = blocks
        self.mode = mode
        self.read_from_jpeg = read_from_jpeg
        self.smallest = 1869  # smallest dataset size (IMD:1869)     4076  199849
        self.resize_mode = resize_mode

    def shuffle(self):
        for dataset in self.dataset_list:
            random.shuffle(dataset.tamp_list)

    def get_PIL_image(self, index):
        it = 0
        while True:
            if index >= len(self.dataset_list[it]):
                index -= len(self.dataset_list[it])
                it += 1
                continue
            return self.dataset_list[it].get_PIL_Image(index)

    def get_filename(self, index):
        it = 0
        while True:
            if index >= len(self.dataset_list[it]):
                index -= len(self.dataset_list[it])
                it += 1
                continue
            return self.dataset_list[it].get_tamp_name(index)

    def __len__(self):
        if self.mode == 'train':
            # class-balanced sampling
            return self.smallest * len(self.dataset_list)
        else:
            return sum([len(lst) for lst in self.dataset_list])

    def __getitem__(self, index):
        if self.mode == 'train':
            if index < self.smallest * len(self.dataset_list):
                return self.dataset_list[index//self.smallest].get_tamp(index % self.smallest, self.resize_mode)
            else:
                raise ValueError("Getitem but Something Wrong")   
            # if index < 4706:
            #     return self.dataset_list[0].get_tamp(index)
            # elif 4706 <= index < 4706+7091:
            #     return self.dataset_list[1].get_tamp(index-4706)
            # # get_tamp函数的作用 返回 tensor(RGB) mask
        else:
            it = 0
            while True:
                if index >= len(self.dataset_list[it]):
                    index -= len(self.dataset_list[it])
                    it += 1
                    continue
                return self.dataset_list[it].get_tamp(index, self.resize_mode)

    def get_info(self):
        s = ""
        for ds in self.dataset_list:
            s += (str(ds)+'('+str(len(ds))+') ')
        s += '\n'
        s += f"crop_size={self.crop_size}, blocks={self.blocks}, mode={self.mode}, read_from_jpeg={self.read_from_jpeg}, class_weight={self.class_weights}\n"
        return s





