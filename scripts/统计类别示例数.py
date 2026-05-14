import os
from collections import Counter

def count_labels(label_dir):
    counter = Counter()
    for file in os.listdir(label_dir):
        if file.endswith('.txt'):
            with open(os.path.join(label_dir, file), 'r') as f:
                # 去重：确保统计的是实例总数
                for line in f:
                    cls_id = int(line.split()[0])
                    counter[cls_id] += 1
    return counter

# 修改为你现在的路径
train_lbl = "/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES/labels/train"
val_lbl = "/root/autodl-tmp/project/ultralytics/TT100K_45CLASSES/labels/val"

train_stats = count_labels(train_lbl)
val_stats = count_labels(val_lbl)

# 获取 data.yaml 里的类名列表（按顺序）
names = ['pn', 'pne', 'i5', 'p11', 'pl40', 'pl50', 'pl80', 'p26', 'pl60', 'i4', 'pl100', 'pl30', 'pl5', 'il60', 'i2', 'i2r', 'p5', 'w57', 'p13', 'p10', 'ip', 'i4l', 'pl120', 'il80', 'p23', 'w59', 'pr40', 'p12', 'ph4.5', 'w55', 'p3', 'pl20', 'pg', 'pm20', 'pl70', 'pm55', 'p27', 'il100', 'w13', 'p19', 'w32', 'ph4', 'ph5', 'p6', 'pm30']

print(f"{'Index':<6} | {'Name':<10} | {'Train Instances':<15} | {'Val Instances':<15} | {'Ratio(V/T)'}")
print("-" * 70)
for i, name in enumerate(names):
    t_count = train_stats[i]
    v_count = val_stats[i]
    ratio = v_count / t_count if t_count > 0 else 0
    print(f"{i:<6} | {name:<10} | {t_count:<15} | {v_count:<15} | {ratio:.2%}")