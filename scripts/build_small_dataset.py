import os
import shutil
import yaml
from PIL import Image

def build_pure_small_dataset():
    # ================= 路径配置 =================
    base_dir = "/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES"
    
    # 原始验证集路径
    img_val_dir = os.path.join(base_dir, "images/val")
    lbl_val_dir = os.path.join(base_dir, "labels/val")
    
    # 新建的纯小目标验证集路径
    img_small_dir = os.path.join(base_dir, "images/val_small")
    lbl_small_dir = os.path.join(base_dir, "labels/val_small")
    
    # COCO 极小目标严格定义：绝对像素面积 < 32*32 (1024)
    AREA_THRESH = 1024 
    # ============================================

    # 创建新目录
    os.makedirs(img_small_dir, exist_ok=True)
    os.makedirs(lbl_small_dir, exist_ok=True)

    print(">>> 正在扫描原始验证集，筛选纯极小目标图片...")
    
    valid_image_count = 0
    total_small_boxes = 0

    # 遍历所有标签文件
    for lbl_name in os.listdir(lbl_val_dir):
        if not lbl_name.endswith('.txt'): continue
        
        stem = os.path.splitext(lbl_name)[0]
        img_name = stem + ".jpg"  # 假设图片为 .jpg，若有 png 请视情况修改
        
        lbl_path = os.path.join(lbl_val_dir, lbl_name)
        img_path = os.path.join(img_val_dir, img_name)
        
        if not os.path.exists(img_path): continue

        # 读取图片获取真实分辨率 (TT100K 通常是 2048x2048)
        with Image.open(img_path) as img:
            W, H = img.size

        with open(lbl_path, 'r') as f:
            lines = f.readlines()

        if len(lines) == 0:
            continue # 跳过没有目标的背景图

        is_pure_small = True
        boxes_in_img = 0

        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                # YOLO 格式: class x_center y_center width height (归一化)
                w_norm, h_norm = float(parts[3]), float(parts[4])
                
                # 还原为物理像素面积
                w_abs = w_norm * W
                h_abs = h_norm * H
                area = w_abs * h_abs
                
                # 只要有一个目标大于等于 1024，这张图就被污染了，直接否决
                if area >= AREA_THRESH:
                    is_pure_small = False
                    break
                boxes_in_img += 1

        # 如果这张图片通过了纯净测试（所有目标都是极小目标）
        if is_pure_small:
            shutil.copy(img_path, os.path.join(img_small_dir, img_name))
            shutil.copy(lbl_path, os.path.join(lbl_small_dir, lbl_name))
            valid_image_count += 1
            total_small_boxes += boxes_in_img

    print(f"✅ 构建完成！")
    print(f"   提取到纯小目标图片: {valid_image_count} 张")
    print(f"   包含极小目标总数:   {total_small_boxes} 个")
    
    # 自动生成配套的 data_small.yaml
    original_yaml = os.path.join(base_dir, "data.yaml")
    small_yaml = os.path.join(base_dir, "data_small000.yaml")
    
    with open(original_yaml, 'r') as f:
        yaml_data = yaml.safe_load(f)
        
    yaml_data['val'] = "images/val_small000"  # 将验证集路径指向新目录
    
    with open(small_yaml, 'w') as f:
        yaml.dump(yaml_data, f, sort_keys=False)
        
    print(f"✅ 已自动生成子集配置文件: {small_yaml}")

if __name__ == "__main__":
    build_pure_small_dataset()