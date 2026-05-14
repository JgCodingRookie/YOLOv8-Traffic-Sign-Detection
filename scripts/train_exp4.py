from ultralytics import YOLO
import os

# 清理缓存防止干扰
cache_path = "/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES/train.cache"
if os.path.exists(cache_path):
    os.remove(cache_path)

# 加载官方预训练模型作为基线
model = YOLO("yolov8s_p2_eca.yaml")
model.load("yolov8s.pt") 

results = model.train(
    data="/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES/data.yaml",
    epochs=100,         
    imgsz=640,          
    device=0,           
    batch=64,           
    workers=12,         
    name="640_NWD_p2_eca", # 输出文件夹名称
    cache=True,         
    
    # ========== 交通标志特供增强 ==========
    fliplr=0.0,         
    flipud=0.0,         
    hsv_h=0.015,        
    hsv_s=0.7,          
    hsv_v=0.4,          
    degrees=10.0,       
    scale=0.5,          
    
    # ========== 复杂背景与长尾分布增强 ==========
    mosaic=0.5,         # 已降至 0.5，保护极小目标
    mixup=0.1,          
    copy_paste=0.4,     # 缓解稀有类别样本不足
    
    # ========== 优化器与调度策略 ==========
    optimizer="AdamW",  
    lr0=0.001,          
    lrf=0.01,           
    cos_lr=True,        
    warmup_epochs=3,    
    close_mosaic=15,    # 最后15轮关闭马赛克冲刺精度
    
    # ========== 训练细节 ==========
    rect=False,         # 必须为 False 配合 Mosaic
    patience=20,        
    save_period=10,     
    plots=True,         
    overlap_mask=True,  
    val=True            
)