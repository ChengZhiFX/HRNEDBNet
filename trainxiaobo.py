import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm
from HRNEDBNet import get_seg_model
from function import load_pre_weights
from sklearn.metrics import f1_score


# 超参数
BATCH_SIZE = 8
LEARNING_RATE = 0.001
EPOCHS = 1000
ALPHA = 0.3
IMAGE_SIZE = 512
MEAN = [0.406, 0.456, 0.485]
STD = [0.225, 0.224, 0.229]
THRESHOLD = 0.5
EDGE_SIZE = 128


# 定义Dice损失函数
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        preds = preds.contiguous()
        targets = targets.contiguous()

        intersection = (preds * targets).sum(dim=(2, 3))
        dice_score = (2. * intersection + self.smooth) / (preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + self.smooth)

        return 1 - dice_score.mean()  # 返回Dice损失


# 定义F1分数计算函数
def calculate_f1(preds, targets, threshold=0.5):
    # 将预测和标签都转换为二值格式
    preds = (preds > threshold).long()  # 阈值化，将连续值转为0或1
    targets = (targets > threshold).long()  # 确保目标标签也为二值

    # 转换为 numpy 数组以计算 F1 分数
    preds = preds.view(-1).cpu().numpy()
    targets = targets.view(-1).cpu().numpy()

    return f1_score(targets, preds)


# 数据集类
class TamperDetectionDataset(Dataset):
    def __init__(self, image_dir, mask_dir, edge_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.edge_dir = edge_dir
        self.transform = transform
        self.image_files = os.listdir(image_dir)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        image = Image.open(os.path.join(self.image_dir, img_name)).convert("RGB")

        base_name, _ = os.path.splitext(img_name)
        mask_name = f"{base_name}_gt.jpg"
        edge_name = f"edge_{mask_name}"

        for ext in ['.jpg', '.png', '.tif']:
            try:
                mask = Image.open(os.path.join(self.mask_dir, mask_name.replace('.jpg', ext))).convert("L")
                edge = Image.open(os.path.join(self.edge_dir, edge_name.replace('.jpg', ext))).convert("L")
                break
            except FileNotFoundError:
                continue

        if self.transform:
            image, mask, edge = self.transform(image, mask, edge)
        image = transforms.ToTensor()(image)
        image = transforms.Normalize(MEAN, STD)(image)

        return image, mask, edge


# 图像变换
class CustomTransform:
    def __call__(self, image, mask, edge):
        if torch.rand(1) > 0.5:
            image = transforms.functional.hflip(image)
            mask = transforms.functional.hflip(mask)
            edge = transforms.functional.hflip(edge)

        if torch.rand(1) > 0.5:
            image = transforms.functional.vflip(image)
            mask = transforms.functional.vflip(mask)
            edge = transforms.functional.vflip(edge)

        image = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))(image)
        mask = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))(mask)
        edge = transforms.Resize((EDGE_SIZE, EDGE_SIZE))(edge)

        return image, transforms.ToTensor()(mask), transforms.ToTensor()(edge)


# 使用自定义变换
transform = CustomTransform()

# 加载数据集
train_dataset = TamperDetectionDataset(
    image_dir="/home/dell/wangzicheng/NEDB-Net-master/data/Casiav2/images/",
    mask_dir="/home/dell/wangzicheng/NEDB-Net-master/data/Casiav2/mask/",
    edge_dir="/home/dell/wangzicheng/NEDB-Net-master/data/Casiav2/edge/",
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# 模型、损失函数和优化器
model = get_seg_model().cuda()
criterion_region = DiceLoss()
criterion_edge = DiceLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 加载预训练权重
pre_model = r"/home/dell/wangzicheng/NEDB-Net-master/resnet34-333f7ec4.pth"
load_pre_weights(model, pre_model)

# 训练循环
best_loss = float('inf')
best_epoch = 0
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    f1_scores = []

    for images, masks, edges in tqdm(train_loader):
        images = images.cuda()
        masks = masks.float().cuda()
        edges = edges.float().cuda()

        optimizer.zero_grad()

        # 前向传播
        outputs, edge_outputs = model(images)
        outputs = torch.sigmoid(outputs)
        edge_outputs = torch.sigmoid(edge_outputs)

        # 计算损失
        loss_region = criterion_region(outputs, masks)
        loss_edge = criterion_edge(edge_outputs, edges)
        loss = ALPHA * loss_region + (1 - ALPHA) * loss_edge
        total_loss += loss.item()

        # 反向传播和优化
        loss.backward()
        optimizer.step()

        # 计算F1分数
        f1 = calculate_f1(outputs, masks, THRESHOLD)
        f1_scores.append(f1)

        torch.cuda.empty_cache()

    avg_loss = total_loss / len(train_loader)
    avg_f1_score = sum(f1_scores) / len(f1_scores)
    print(f'Epoch [{epoch + 1}/{EPOCHS}], Loss: {avg_loss:.4f}, F1 Score: {avg_f1_score:.4f}')

    # 检查当前损失是否优于最优损失
    if avg_loss < best_loss:
        best_loss = avg_loss
        best_epoch = epoch + 1
        torch.save(model.state_dict(), 'weights_no_last_bn_relu.pth')

print(f'Best model saved at epoch {best_epoch} with loss {best_loss:.4f}')


