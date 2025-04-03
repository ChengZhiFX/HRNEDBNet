import os
import cv2
import numpy as np
from PIL import Image
import argparse


def process_mask(mask_path):
    """
    处理mask图像，执行膨胀和腐蚀操作，并返回膨胀和腐蚀的边缘图像。
    """
    # 读取mask图像，并转换为灰度图（0-255的单通道图像）
    mask = Image.open(mask_path).convert("L")  # L模式为灰度图
    mask = np.array(mask)  # 转换为NumPy数组

    # 确保mask的值在0到255之间
    mask = np.clip(mask, 0, 255)

    # 膨胀操作
    kernel = np.ones((5, 5), np.uint8)  # 定义一个5x5的结构元素
    dilated_mask = cv2.dilate(mask, kernel, iterations=1)

    # 腐蚀操作
    eroded_mask = cv2.erode(mask, kernel, iterations=1)

    # 计算膨胀操作边缘
    dilated_edges = dilated_mask - mask

    # 计算腐蚀操作边缘
    eroded_edges = mask - eroded_mask

    # 计算最终边缘图像：膨胀边缘减去腐蚀边缘
    edge_image = dilated_edges - eroded_edges

    return edge_image


def process_directory(input_dir, output_dir):
    """
    处理输入文件夹中的所有mask图像，并将最终边缘图像保存在输出文件夹中。
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)  # 如果输出文件夹不存在，创建该文件夹

    # 遍历输入文件夹中的所有文件
    for filename in os.listdir(input_dir):
        # 获取文件的完整路径
        mask_path = os.path.join(input_dir, filename)

        # 确保是图像文件，且为需要处理的mask文件（可以根据扩展名进行过滤）
        if filename.endswith(('.png', '.jpg', '.jpeg', '.tif')):
            print(f"Processing {filename}...")

            # 处理mask图像，获得最终边缘图像
            edge_image = process_mask(mask_path)

            # 保存最终边缘图像
            base_name = os.path.splitext(filename)[0]  # 获取文件名（不含扩展名）

            # 生成保存路径
            edge_image_path = os.path.join(output_dir, f"{base_name}.png")

            # 保存最终的边缘图像
            cv2.imwrite(edge_image_path, edge_image)  # 保存最终的边缘图像

            print(f"Saved final edge image for {filename}")


def main():
    # 创建参数解析器
    parser = argparse.ArgumentParser(description='Process mask images to generate edge images.')

    # 添加参数
    parser.add_argument('-i', '--input', required=True, help='Input directory containing mask images')
    parser.add_argument('-o', '--output', required=True, help='Output directory to save edge images')

    # 解析参数
    args = parser.parse_args()

    # 检查输入目录是否存在
    if not os.path.exists(args.input):
        print(f"Error: Input directory '{args.input}' does not exist!")
        return

    # 执行处理
    process_directory(args.input, args.output)
    print("All masks processed and final edges saved.")


if __name__ == "__main__":
    main()