"""
模型检测结果对比可视化脚本
生成基线 vs 完全体的检测结果对比图
使用方法：python compare_models_visual.py
"""

import cv2
import argparse
from pathlib import Path
from ultralytics import YOLO
import numpy as np
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description='模型检测结果对比可视化')
    
    # ========== 请修改这里的路径为你的实际路径 ==========
    parser.add_argument('--baseline', type=str, 
                        default='runs/detect/640_baseline/weights/best.pt',
                        help='基线模型权重路径')
    parser.add_argument('--improved', type=str,
                        default='runs/detect/640_NWD_p2_eca/weights/best.pt',
                        help='完全体模型权重路径')
    parser.add_argument('--img_dir', type=str,
                        default='TT100K_45CLASSES/images/val_weather',
                        help='测试图片目录')
    parser.add_argument('--output_dir', type=str,
                        default='comparison_weather',
                        help='结果输出目录')
    # =================================================
    
    parser.add_argument('--conf', type=float, default=0.25,
                        help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.45,
                        help='NMS IoU阈值')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='推理图像尺寸')
    parser.add_argument('--max_images', type=int, default=50,
                        help='最多处理的图片数量（默认50）')
    parser.add_argument('--device', type=str, default='cpu',
                        help='设备')
    return parser.parse_args()


def draw_detections(img, detections, color=(0, 255, 0), line_width=2):
    """在图像上绘制检测框"""
    img_copy = img.copy()
    for det in detections:
        bbox = det['bbox'].astype(int)
        conf = det['conf']
        class_name = det['class_name']
        label = f"{class_name}: {conf:.2f}"
        cv2.rectangle(img_copy, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, line_width)
        cv2.putText(img_copy, label, (bbox[0], bbox[1]-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, line_width)
    return img_copy


def get_detections(result):
    """提取检测结果"""
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            detections.append({
                'class': cls_id,
                'class_name': result.names[cls_id],
                'conf': conf,
                'bbox': xyxy
            })
    return detections


def main():
    args = parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建子目录
    comparison_dir = output_dir / "comparison"
    baseline_dir = output_dir / "baseline_only"
    improved_dir = output_dir / "improved_only"
    
    for d in [comparison_dir, baseline_dir, improved_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    # 获取图片列表
    img_dir = Path(args.img_dir)
    img_paths = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    
    if args.max_images:
        img_paths = img_paths[:args.max_images]
    
    print(f"找到 {len(img_paths)} 张图片")
    
    # 加载模型
    print("加载基线模型...")
    baseline_model = YOLO(args.baseline)
    print("加载完全体模型...")
    improved_model = YOLO(args.improved)
    
    # 统计
    improved_only_count = 0
    
    # 处理每张图片
    print("\n生成对比图...")
    for img_path in tqdm(img_paths):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        img_name = img_path.stem
        
        # 基线检测
        baseline_result = baseline_model(img_path, conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=args.device)[0]
        baseline_dets = get_detections(baseline_result)
        
        # 完全体检测
        improved_result = improved_model(img_path, conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=args.device)[0]
        improved_dets = get_detections(improved_result)
        
        # 判断是否有新检测
        baseline_ids = {(d['bbox'][0], d['bbox'][1], d['bbox'][2], d['bbox'][3]) for d in baseline_dets}
        improved_ids = {(d['bbox'][0], d['bbox'][1], d['bbox'][2], d['bbox'][3]) for d in improved_dets}
        
        new_detections = improved_ids - baseline_ids
        
        if len(new_detections) > 0:
            improved_only_count += 1
            # 绘制对比图（并排显示）
            img_baseline = draw_detections(img, baseline_dets, color=(0, 255, 0))
            img_improved = draw_detections(img, improved_dets, color=(0, 255, 0))
            
            # 在完全体结果中用红色框标出新检测到的目标
            for det in improved_dets:
                bbox = det['bbox'].astype(int)
                bbox_tuple = (bbox[0], bbox[1], bbox[2], bbox[3])
                if bbox_tuple in new_detections:
                    cv2.rectangle(img_improved, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 0, 255), 3)
                    label = f"NEW: {det['class_name']}: {det['conf']:.2f}"
                    cv2.putText(img_improved, label, (bbox[0], bbox[1]-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # 并排拼接
            h, w = img.shape[:2]
            comparison = np.hstack([img_baseline, img_improved])
            
            # 添加文字标签
            cv2.putText(comparison, "Baseline", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(comparison, "Improved (Red = New Detection)", (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # 保存
            cv2.imwrite(str(comparison_dir / f"{img_name}_comparison.jpg"), comparison)
            
            # 同时保存单独的结果
            cv2.imwrite(str(baseline_dir / f"{img_name}_baseline.jpg"), img_baseline)
            cv2.imwrite(str(improved_dir / f"{img_name}_improved.jpg"), img_improved)
    
    print(f"\n完成！")
    print(f"找到 {improved_only_count} 张完全体有新增检测的图片")
    print(f"结果保存在: {output_dir}")
    print(f"  - comparison/: 并排对比图（绿框=检测，红框=新增）")
    print(f"  - baseline_only/: 基线检测结果")
    print(f"  - improved_only/: 完全体检测结果")


if __name__ == "__main__":
    main()