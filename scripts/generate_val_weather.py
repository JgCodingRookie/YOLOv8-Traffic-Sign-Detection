import cv2
import numpy as np
import os
import shutil
import glob
import random
import albumentations as A
from tqdm import tqdm

# 路径配置
base_dir = "/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES"
val_images_dir = os.path.join(base_dir, "images/val")
val_labels_dir = os.path.join(base_dir, "labels/val")

# 输出的恶劣天气数据集路径
out_images_dir = os.path.join(base_dir, "images/val_weather")
out_labels_dir = os.path.join(base_dir, "labels/val_weather")

# 清空并重新创建输出文件夹
if os.path.exists(out_images_dir):
    shutil.rmtree(out_images_dir)
if os.path.exists(out_labels_dir):
    shutil.rmtree(out_labels_dir)
os.makedirs(out_images_dir, exist_ok=True)
os.makedirs(out_labels_dir, exist_ok=True)

# 1. 拷贝标签文件
print(">>> 正在同步验证集标签...")
labels = glob.glob(os.path.join(val_labels_dir, "*.txt"))
for label_file in tqdm(labels, desc="Copying Labels"):
    shutil.copy(label_file, out_labels_dir)

# 2. 定义温和级 (Moderate-level) Albumentations 变换流
weather_transforms = [
    # 模拟轻/中度雾 (Moderate Fog)
    # 逻辑调整: fog_coef_upper 从 0.7 降至 0.3，避免画面泛白导致特征完全丢失
    A.Compose([A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, alpha_coef=0.08, p=1.0)]),
    
    # 模拟中雨/阵雨 (Moderate Rain)
    # 逻辑调整: brightness_coefficient 提升至 0.9 (减少全局变暗)，blur_value 降至 1 (降低雨滴带来的空间模糊效应)
    A.Compose([A.RandomRain(brightness_coefficient=0.9, drop_width=1, drop_length=10, blur_value=1, p=1.0)]),
    
    # 模拟阴天/黄昏弱光 (Low-light Environment)
    # 逻辑调整: brightness_limit 从 (-0.6, -0.4) 调整为 (-0.3, -0.15)，防止因过暗导致梯度消失
    A.Compose([A.RandomBrightnessContrast(brightness_limit=(-0.3, -0.15), contrast_limit=(-0.2, 0.0), p=1.0)]),
    
    # 模拟温和逆光/车灯眩光 (Mild Sun Flare)
    # 逻辑调整: 光晕环数量 (num_flare_circles) 降至 1-3，光源半径 (src_radius) 从 300 缩减至 150，防止大面积光斑覆盖标志物
    A.Compose([A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), angle_lower=0, angle_upper=1, num_flare_circles_lower=1, num_flare_circles_upper=3, src_radius=150, p=1.0)])
]

# 3. 开始批量生成温和恶劣天气图片
print("\n>>> 正在使用 Albumentations 生成环境退化测试集...")
image_files = glob.glob(os.path.join(val_images_dir, "*.jpg"))

for img_path in tqdm(image_files, desc="Applying A.Weather Effects"):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        continue
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
    transform = random.choice(weather_transforms)
    augmented = transform(image=img_rgb)
    img_weather_rgb = augmented['image']
    
    img_weather_bgr = cv2.cvtColor(img_weather_rgb, cv2.COLOR_RGB2BGR)
        
    filename = os.path.basename(img_path)
    save_path = os.path.join(out_images_dir, filename)
    cv2.imwrite(save_path, img_weather_bgr)

print(f"\n✅ 温和气象测试集生成完毕。")