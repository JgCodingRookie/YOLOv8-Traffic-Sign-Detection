import os
os.environ['OMP_NUM_THREADS'] = '1'

from ultralytics import YOLO

# 每次测试前，必须清理缓存，防止读取串台！
cache_path = "/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES/train.cache"
if os.path.exists(cache_path):
    os.remove(cache_path)

# ==========================================
# 🚀 在这里修改你要测试的新 yaml 配置文件名！
# ==========================================
TRIAL_YAML = "try.yaml"  # 比如你正在试的 SPD
TRIAL_NAME = "try8_NWD_ECA"    # 给这次试错起个名字

# print(f"[{TRIAL_NAME}] 快速试错启动！网络结构：{TRIAL_YAML}")

model = YOLO(TRIAL_YAML) 
model.load("yolov8s.pt") 

results = model.train(
    data="/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES/data.yaml",
    name=TRIAL_NAME,
    deterministic=False, 
    
    # 🌟 快速试错核心修改 🌟
    epochs=30,           # 【核心】只跑 30 轮，看前期潜力
    warmup_epochs=3,     # 保持 3 轮预热不变，让未初始化的新网络层平稳启动
    patience=0,          # 试错不需要早停，必须跑满 30 轮看曲线
    close_mosaic=0,      # 短周期不需要关闭马赛克，保持数据强增强
    
    # 其他超参数绝对锁死，保证公平
    imgsz=640, device=0, batch=64, workers=12, cache=True,
    fliplr=0.0, flipud=0.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10.0, scale=0.5,
    mosaic=0.5, mixup=0.1, copy_paste=0.4,
    optimizer="AdamW", lr0=0.001, lrf=0.01, cos_lr=True, 
    rect=False, save_period=10, plots=True, overlap_mask=True, val=True
)