from ultralytics import YOLO
import pandas as pd

def extract_per_class_map(weight_path, data_yaml, output_csv):
    print(f"正在加载模型权重: {weight_path}")
    model = YOLO(weight_path)
    
    # 强制在正常验证集上跑一遍评估
    print("开始进行验证集评估，请稍候...")
    metrics = model.val(data=data_yaml, split="val", verbose=False)
    
    # 提取评估数据
    # metrics.box.ap_class_index 返回参与了评估的类别索引列表
    # metrics.box.ap50 返回这些类别对应的 mAP@0.5 数组
    class_indices = metrics.box.ap_class_index
    map50_array = metrics.box.ap50
    
    # 将索引映射回真实的类别名称 (如 'pn', 'pne')
    results = []
    for i, class_idx in enumerate(class_indices):
        class_name = model.names[class_idx]
        map50 = round(map50_array[i] * 100, 2)  # 乘以100换算成百分比，保留两位小数
        results.append({"Category": class_name, "mAP50 (%)": map50})
    
    # 转换成 DataFrame 并保存
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"✅ 提取成功！各类别 mAP 数据已保存至: {output_csv}")

if __name__ == "__main__":
    # ========== 请在这里修改你的路径 ==========
    DATA_YAML = "TT100K_45CLASSES/data.yaml"  # 你的数据集配置文件路径
    
    # 1. 提取基线模型数据
    BASELINE_WEIGHT = "runs/detect/640_baseline/weights/best.pt"
    extract_per_class_map(BASELINE_WEIGHT, DATA_YAML, "baseline_map.csv")
    
    # 2. 提取完全体模型数据
    OURS_WEIGHT = "runs/detect/640_NWD_p2_eca/weights/best.pt"
    extract_per_class_map(OURS_WEIGHT, DATA_YAML, "ours_map.csv")