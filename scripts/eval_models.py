import os
os.environ['OMP_NUM_THREADS'] = '1'
from ultralytics import YOLO

def evaluate_all_dimensions(model_name, weights_path):
    print(f"\n{'='*60}")
    print(f"🚀 启动终极三维评估引擎: {model_name}")
    print(f"加载权重: {weights_path}")
    print(f"{'='*60}\n")

    model = YOLO(weights_path)
    
    # 基础路径，确保与你 AutoDL 的目录结构一致
    base_path = "/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES"
    
    # ---------------------------------------------------------
    # 维度 1：正常纯净验证集 (测定模型的基础宏观感知能力)
    # ---------------------------------------------------------
    print(">>> [1/3] 正在评估: 正常验证集 (Clean Weather) ...")
    clean_metrics = model.val(
        data=f"{base_path}/data.yaml",
        imgsz=640,
        device=0,
        batch=16,
        name=f"eval_clean_{model_name}",
        plots=False,
        verbose=False # 关闭进度条防刷屏
    )
    map_clean = clean_metrics.box.map50

    # ---------------------------------------------------------
    # 维度 2：恶劣天气验证集 (测定对抗气象噪声的鲁棒性)
    # ---------------------------------------------------------
    print("\n>>> [2/3] 正在评估: 恶劣天气验证集 (Adverse Weather) ...")
    weather_metrics = model.val(
        data=f"{base_path}/data_weather.yaml",
        imgsz=640,
        device=0,
        batch=16,
        name=f"eval_weather_{model_name}",
        plots=False,
        verbose=False
    )
    map_weather = weather_metrics.box.map50

    # ---------------------------------------------------------
    # 维度 3：纯小目标验证子集 (测定亚像素级特征极限感知力)
    # ---------------------------------------------------------
    print("\n>>> [3/3] 正在评估: 纯小目标验证子集 (Pure Small Objects) ...")
    small_metrics = model.val(
        data=f"{base_path}/data_small.yaml",  # 使用刚才剥离出的 400 张纯净图片
        imgsz=640,
        device=0,
        batch=16,
        name=f"eval_small_{model_name}",
        plots=False,
        verbose=False
    )
    map_small = small_metrics.box.map50

    # ---------------------------------------------------------
    # 终极成绩单输出
    # ---------------------------------------------------------
    print(f"\n{'='*40}")
    print(f" 🏆 【{model_name}】 核心指标成绩单 🏆")
    print(f"{'='*40}")
    print(f"🌞 正常集 mAP@0.5:      {map_clean:.4f}  (基准宏观精度)")
    print(f"🌧️ 恶劣天气 mAP@0.5:    {map_weather:.4f}  (抗环境干扰鲁棒性)")
    print(f"🔬 极小目标 mAP@0.5:    {map_small:.4f}  (尺度极限感知力)")
    print(f"{'='*40}\n")

if __name__ == "__main__":
    # ================= 实验配置区 =================
    # 每次跑不同的模型，只需要修改以下两行
    
    # 第一次测试：Baseline
    MODEL_NAME = "640_NWD" 
    WEIGHTS_PATH = "/root/autodl-tmp/project/ultralytics/runs/detect/640_NWD/weights/best.pt"
    
    # 第二次测试：NWD (测完 Baseline 后，将上面两行注释，解开下面两行的注释再运行一次)
    # MODEL_NAME = "NWD" 
    # WEIGHTS_PATH = "/root/autodl-tmp/project/ultralytics/runs/detect/NWD/weights/best.pt"
    # ============================================
    
    evaluate_all_dimensions(MODEL_NAME, WEIGHTS_PATH)