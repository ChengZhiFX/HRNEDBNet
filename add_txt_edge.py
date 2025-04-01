import os

def add_edge_to_txt(original_txt_path, new_txt_path, edge_dir="sp_edges", edge_suffix=".png"):
    """
    :param original_txt_path: 原始txt文件路径（每行：image_path,mask_path）
    :param new_txt_path: 新txt文件保存路径（每行：image_path,mask_path,edge_path）
    :param edge_dir: 边缘数据存放的目录名（默认为"sp_edges"）
    :param edge_suffix: 边缘文件的后缀（默认为".png"）
    """
    with open(original_txt_path, 'r') as f_in, open(new_txt_path, 'w') as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue

            # 分割原始行
            parts = line.split(',')
            if len(parts) != 2:
                print(f"跳过无效行: {line}")
                continue

            image_path, mask_path = parts[0].strip(), parts[1].strip()

            # 从mask路径生成edge路径（替换目录名和文件后缀）
            mask_filename = os.path.basename(mask_path)
            edge_filename = os.path.splitext(mask_filename)[0] + edge_suffix  # 保留原名，仅修改后缀
            edge_path = f"{edge_dir}/{edge_filename}"  # 强制使用正斜杠

            # 写入新行
            new_line = f"{image_path},{mask_path},{edge_path}\n"
            f_out.write(new_line)

    print(f"新文件已生成: {new_txt_path}")


original_txt = "./Splicing/data/sp_COCO_train_list.txt"  # 原始文件路径
new_txt = "./Splicing/data/sp_COCO_train_with_edges_list.txt"  # 新文件路径
add_edge_to_txt(original_txt, new_txt, edge_dir="sp_edges", edge_suffix=".png")
