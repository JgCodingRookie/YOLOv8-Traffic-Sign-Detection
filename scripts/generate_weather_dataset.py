import cv2
import numpy as np
import os
import random
import shutil
from tqdm import tqdm

# ================= 配置区域 =================
# 你的 AutoDL 真实 train 文件夹路径
IMAGES_DIR = "/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES/images/train"
LABELS_DIR = "/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES/labels/train"

AUGMENT_RATIO = 0.30  # 扩充比例：抽取 30% 的原始数据进行恶劣天气合成
# ============================================

def add_rain(image):
    """雨天合成：模拟高频雨丝白噪声与局部遮挡"""
    h, w, _ = image.shape
    noise = np.zeros((h, w), dtype=np.uint8)
    
    # 温和的雨滴数量
    drop_num = random.randint(300, 500) 
    
    for _ in range(drop_num):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        length = random.randint(10, 20)
        angle = random.uniform(0.8, 1.2)
        x2 = min(w - 1, int(x + length * angle))
        y2 = min(h - 1, int(y + length))
        cv2.line(noise, (x, y), (x2, y2), 255, 1)
    
    noise = cv2.blur(noise, (3, 3))
    noise_rgb = cv2.cvtColor(noise, cv2.COLOR_GRAY2BGR)
    
    # 稍微压暗环境，叠加雨丝，透明度设为 0.15 保证不过度遮挡
    darkened = cv2.convertScaleAbs(image, alpha=0.85, beta=0)
    result = cv2.addWeighted(darkened, 1.0, noise_rgb, 0.15, 0)
    return result

def add_fog(image):
    """雾天合成：基于大气物理散射模型的白雾叠加"""
    h, w, _ = image.shape
    fog_layer = np.full((h, w, 3), 255, dtype=np.uint8)
    
    # 薄雾级别的透射率
    alpha = random.uniform(0.25, 0.4) 
    
    result = cv2.addWeighted(image, 1 - alpha, fog_layer, alpha, 0)
    result = cv2.convertScaleAbs(result, alpha=0.9, beta=0)
    return result

def add_low_light(image):
    """弱光合成：基于非线性 Gamma 变换的路况暗化"""
    # 直接使用大于 1 的 Gamma，确保一定是变暗的 (1.5 傍晚 -> 2.2 夜间)
    gamma = random.uniform(1.8, 2.5) 
    
    # 正确的光度学 Gamma 曲线衰减计算
    table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    result = cv2.LUT(image, table)
    
    # 弱光下降低 20% 色彩饱和度模拟夜间视觉特性
    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = hsv[:, :, 1] * 0.80 
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return result

def process_augmentation():
    # 1. 获取所有原始图片（排除已经以 aug_ 开头的图片，防止重复增强）
    all_images = [f for f in os.listdir(IMAGES_DIR) if f.endswith(('.jpg', '.png')) and not f.startswith('aug_')]
    
    if not all_images:
        print("❌ 未在指定目录找到图片，请检查路径！")
        return

    # 2. 计算需要扩充的数量并随机抽样
    sample_size = int(len(all_images) * AUGMENT_RATIO)
    sampled_images = random.sample(all_images, sample_size)
    print(f"📦 发现 {len(all_images)} 张原图，准备随机抽取 {sample_size} 张合成复杂气象。")

    # 定义天气增强函数库
    weather_funcs = {
        'rain': add_rain,
        'fog': add_fog,
        'lowlight': add_low_light
    }

    success_count = 0

    # 3. 开始遍历处理
    for img_name in tqdm(sampled_images, desc="合成恶劣天气样本"):
        img_path = os.path.join(IMAGES_DIR, img_name)
        base_name, ext = os.path.splitext(img_name)
        
        # 对应的标签文件路径
        label_name = base_name + '.txt'
        label_path = os.path.join(LABELS_DIR, label_name)

        # 如果原图没有对应标签，直接跳过以保证数据集对齐
        if not os.path.exists(label_path):
            continue

        # 核心逻辑：随机选择且仅选择一种天气进行单次增强
        weather_type = random.choice(list(weather_funcs.keys()))
        func = weather_funcs[weather_type]

        # 读取图片并处理
        image = cv2.imread(img_path)
        if image is None:
            continue
            
        aug_image = func(image)

        # 新的文件命名规范 (aug_前缀)，方便后期论文统计与清理排查
        new_img_name = f"aug_{base_name}_{weather_type}{ext}"
        new_label_name = f"aug_{base_name}_{weather_type}.txt"
        
        new_img_path = os.path.join(IMAGES_DIR, new_img_name)
        new_label_path = os.path.join(LABELS_DIR, new_label_name)

        # 保存增强后的图片
        cv2.imwrite(new_img_path, aug_image)
        # 将原图标签文件直接复制给新生成的图片
        shutil.copy(label_path, new_label_path)
        
        success_count += 1

    print("\n✅ 数据集离线扩充完毕！")
    print(f"🎉 成功向训练集中追加了 {success_count} 张带有标签的恶劣天气图像。")
    print("环境先验已注入，现在可以去启动那三个 retrain 训练脚本了！")

if __name__ == "__main__":
    process_augmentation()