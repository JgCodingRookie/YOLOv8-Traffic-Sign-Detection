"""
统计测试集照片数量脚本
支持统计：总数量、按类别统计、按尺寸统计、按文件夹统计
使用方法：python count_test_images.py
"""

import os
import cv2
import json
from pathlib import Path
from collections import Counter, defaultdict
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='统计测试集照片数量')
    
    # ========== 请修改这里的路径为你的实际路径 ==========
    parser.add_argument('--img_dir', type=str,
                        default='TT100K_45CLASSES/images/val_small',
                        help='测试图片目录')
    parser.add_argument('--label_dir', type=str,
                        default='TT100K_45CLASSES/labels/val_small',
                        help='测试标签目录（用于统计类别分布）')
    parser.add_argument('--data_yaml', type=str,
                        default='TT100K_45CLASSES/data.yaml',
                        help='数据集配置文件（用于获取类别名称）')
    # =================================================
    
    parser.add_argument('--output', type=str,
                        default='valsmall_set_stats.txt',
                        help='统计结果输出文件')
    parser.add_argument('--detailed', action='store_true', default=True,
                        help='是否输出详细统计（按类别）')
    return parser.parse_args()


def count_images(img_dir):
    """统计图片数量"""
    img_dir = Path(img_dir)
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.PNG']
    images = []
    for ext in extensions:
        images.extend(img_dir.glob(ext))
    
    # 统计尺寸分布
    sizes = []
    for img_path in images[:100]:  # 只统计前100张避免太慢
        try:
            img = cv2.imread(str(img_path))
            if img is not None:
                h, w = img.shape[:2]
                sizes.append((w, h))
        except:
            pass
    
    size_counter = Counter(sizes)
    
    return {
        'total': len(images),
        'extensions': Counter([img.suffix for img in images]),
        'sizes': size_counter
    }


def count_labels(label_dir, class_names=None):
    """统计标签数量"""
    label_dir = Path(label_dir)
    if not label_dir.exists():
        return {'total': 0, 'by_class': {}, 'by_image': []}
    
    label_files = list(label_dir.glob("*.txt"))
    
    total_objects = 0
    objects_by_class = defaultdict(int)
    objects_by_image = []
    
    for label_file in label_files:
        image_objects = 0
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    objects_by_class[cls_id] += 1
                    total_objects += 1
                    image_objects += 1
        objects_by_image.append(image_objects)
    
    # 转换为可读的类别名称
    if class_names:
        named_counts = {}
        for cls_id, count in objects_by_class.items():
            name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
            named_counts[name] = count
    else:
        named_counts = dict(objects_by_class)
    
    return {
        'total_images_with_labels': len([f for f in label_files]),
        'total_objects': total_objects,
        'by_class': named_counts,
        'avg_objects_per_image': total_objects / len(label_files) if label_files else 0,
        'max_objects_per_image': max(objects_by_image) if objects_by_image else 0,
        'min_objects_per_image': min(objects_by_image) if objects_by_image else 0
    }


def load_class_names(data_yaml):
    """从 data.yaml 加载类别名称"""
    try:
        import yaml
        with open(data_yaml, 'r') as f:
            data = yaml.safe_load(f)
        return data.get('names', [])
    except Exception as e:
        print(f"警告：无法读取 {data_yaml}，错误: {e}")
        return None


def main():
    args = parse_args()
    
    print("="*60)
    print("测试集统计报告")
    print("="*60)
    
    results = {}
    
    # 1. 统计图片
    print(f"\n📁 图片目录: {args.img_dir}")
    img_stats = count_images(args.img_dir)
    results['images'] = img_stats
    
    print(f"\n📊 图片统计:")
    print(f"   - 总图片数: {img_stats['total']}")
    print(f"   - 格式分布: {dict(img_stats['extensions'])}")
    if img_stats['sizes']:
        print(f"   - 主要尺寸: {dict(list(img_stats['sizes'].items())[:5])}")
    
    # 2. 统计标签
    print(f"\n🏷️ 标签目录: {args.label_dir}")
    class_names = load_class_names(args.data_yaml)
    label_stats = count_labels(args.label_dir, class_names)
    results['labels'] = label_stats
    
    print(f"\n📊 标签统计:")
    print(f"   - 有标注的图片数: {label_stats['total_images_with_labels']}")
    print(f"   - 总标注目标数: {label_stats['total_objects']}")
    print(f"   - 平均每图目标数: {label_stats['avg_objects_per_image']:.2f}")
    print(f"   - 单图最多目标数: {label_stats['max_objects_per_image']}")
    print(f"   - 单图最少目标数: {label_stats['min_objects_per_image']}")
    
    # 3. 按类别统计（详细）
    if args.detailed and label_stats['by_class']:
        print(f"\n📊 各类别标注数量（Top 20）:")
        sorted_classes = sorted(label_stats['by_class'].items(), key=lambda x: x[1], reverse=True)
        for i, (cls_name, count) in enumerate(sorted_classes[:20], 1):
            print(f"   {i:2d}. {cls_name}: {count}")
        
        # 保存完整列表到文件
        if len(sorted_classes) > 20:
            print(f"\n   ... 共 {len(sorted_classes)} 个类别，完整列表见输出文件")
    
    # 4. 保存报告
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("测试集统计报告\n")
        f.write(f"生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")
        
        f.write("【图片统计】\n")
        f.write(f"  图片目录: {args.img_dir}\n")
        f.write(f"  总图片数: {img_stats['total']}\n")
        f.write(f"  格式分布: {dict(img_stats['extensions'])}\n\n")
        
        f.write("【标签统计】\n")
        f.write(f"  标签目录: {args.label_dir}\n")
        f.write(f"  有标注的图片数: {label_stats['total_images_with_labels']}\n")
        f.write(f"  总标注目标数: {label_stats['total_objects']}\n")
        f.write(f"  平均每图目标数: {label_stats['avg_objects_per_image']:.2f}\n")
        f.write(f"  单图最多目标数: {label_stats['max_objects_per_image']}\n")
        f.write(f"  单图最少目标数: {label_stats['min_objects_per_image']}\n\n")
        
        f.write("【各类别标注数量】\n")
        sorted_classes = sorted(label_stats['by_class'].items(), key=lambda x: x[1], reverse=True)
        for cls_name, count in sorted_classes:
            f.write(f"  {cls_name}: {count}\n")
    
    print(f"\n💾 详细报告已保存到: {args.output}")
    
    # 5. 汇总表格（方便复制到论文）
    print("\n" + "="*60)
    print("论文用统计表格（可直接复制）")
    print("="*60)
    print("| 统计项 | 数量 |")
    print("|--------|------|")
    print(f"| 测试集图片数 | {img_stats['total']} |")
    print(f"| 测试集标注目标数 | {label_stats['total_objects']} |")
    print(f"| 平均每图目标数 | {label_stats['avg_objects_per_image']:.2f} |")
    print(f"| 类别数 | {len(label_stats['by_class'])} |")
    print("="*60)
    
    return results


if __name__ == "__main__":
    main()