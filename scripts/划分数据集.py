import os
import random
import shutil
from tqdm import tqdm
from collections import defaultdict

def split_dataset(src_root, train_ratio=0.8):
    """
    src_root: 包含 images 和 labels 的根目录
    train_ratio: 训练集比例
    """
    img_dir = os.path.join(src_root, "images")
    lbl_dir = os.path.join(src_root, "labels")
    
    # 创建目标文件夹
    for split in ['train', 'val']:
        os.makedirs(os.path.join(src_root, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(src_root, split, "labels"), exist_ok=True)

    # 1. 获取所有文件名（不带后缀）
    all_names = [f[:-4] for f in os.listdir(lbl_dir) if f.endswith('.txt')]
    
    # 2. 统计每个文件包含的类别
    file_to_classes = defaultdict(list)
    class_to_files = defaultdict(list)
    
    print("正在扫描标签文件...")
    for name in all_names:
        with open(os.path.join(lbl_dir, f"{name}.txt"), 'r') as f:
            for line in f:
                cls_id = int(line.split()[0])
                file_to_classes[name].append(cls_id)
                class_to_files[cls_id].append(name)

    # 3. 类平衡划分逻辑
    val_names = set()
    # 按照类别样本数从少到多排序，优先处理稀有类
    sorted_classes = sorted(class_to_files.keys(), key=lambda x: len(class_to_files[x]))
    
    print("正在执行类平衡划分...")
    for cls_id in sorted_classes:
        files = class_to_files[cls_id]
        # 计算该类已经进入验证集的文件数量
        current_val_count = sum(1 for f in files if f in val_names)
        # 目标验证集数量
        target_val_count = int(len(files) * (1 - train_ratio))
        
        if current_val_count < target_val_count:
            # 还需要补齐的数量
            needed = target_val_count - current_val_count
            # 从未被分配的文件中随机抽取
            potential_files = [f for f in files if f not in val_names]
            random.shuffle(potential_files)
            val_names.update(potential_files[:needed])

    train_names = [f for f in all_names if f not in val_names]

    # 4. 执行文件移动（或复制，建议先用复制防止出错）
    print(f"划分完成: 训练集 {len(train_names)} 张, 验证集 {len(val_names)} 张")
    
    def copy_files(names, target_split):
        for name in tqdm(names, desc=f"Copying to {target_split}"):
            # 图片扩展名可能是 .jpg 或 .png，需适配 TT100K
            img_ext = ".jpg" 
            src_img = os.path.join(img_dir, name + img_ext)
            if not os.path.exists(src_img):
                img_ext = ".png"
                src_img = os.path.join(img_dir, name + img_ext)
            
            shutil.copy(src_img, os.path.join(src_root, target_split, "images", name + img_ext))
            shutil.copy(os.path.join(lbl_dir, name + ".txt"), os.path.join(src_root, target_split, "labels", name + ".txt"))

    copy_files(train_names, "train")
    copy_files(val_names, "val")
    print("🎉 所有文件已成功存放到 train 和 val 文件夹下！")

if __name__ == "__main__":
    # 请根据你的实际路径修改此处的 root 路径
    dataset_root = "/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES/all_data"
    split_dataset(dataset_root)