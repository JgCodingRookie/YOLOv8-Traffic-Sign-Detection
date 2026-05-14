import json
from collections import Counter

# 加载标注文件
with open('D:/下载/tt100k_2021/tt100k_2021/annotations_all.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 统计每个类别的数量
category_counts = Counter()

for img_id, img_data in data['imgs'].items():
    for obj in img_data.get('objects', []):
        category_counts[obj['category']] += 1

# 按数量降序排序
sorted_categories = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)

# 打印统计结果
print(f"总类别数: {len(category_counts)}")
print("\n各类别实例数量（前50个）:")
for cat, count in sorted_categories[:50]:
    print(f"  {cat}: {count}")

# 找出实例数超过 100 的类别
abundant_categories = [cat for cat, count in category_counts.items() if count >= 100]
print(f"\n实例数 >= 100 的类别数: {len(abundant_categories)}")
print(f"这些类别: {abundant_categories}")