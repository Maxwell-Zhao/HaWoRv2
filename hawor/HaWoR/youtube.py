import json
import os
import numpy as np

# 配置路径（需与处理脚本中的配置完全一致）
metadata_path = "/mnt/rynnbot_hangzhou/haoyu/beihang_new/data/metadata/dataset.jsonl"
video_root = "/mnt/rynnbot_hangzhou/haoyu/beihang_new/data/videos_out/videos"
output_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/Youtube"

# 1. 读取元数据
all_data = []
with open(metadata_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            all_data.append(json.loads(line))

# 2. 遍历并获取配对路径
for item in all_data[2:5]:  # 这里只取前5个作为示例
    video_rel_path = item['video']
    video_abs_path = os.path.join(video_root, video_rel_path)
    sub_dir = video_rel_path.replace('.mp4', '')
    
    depth_npz_path = os.path.join(output_root, sub_dir, "exports/mini_npz/results.npz")
    
    print("-" * 30)
    print(f"视频路径: {video_abs_path}")
    print(f"深度结果: {depth_npz_path}")
    
    if os.path.exists(depth_npz_path):
        print("状态: [已完成] 结果文件存在")
        try:
          data = np.load(depth_npz_path, allow_pickle=True)
          depth = data['depth']
          extrinsics = data['extrinsics']
          intrinsics = data['intrinsics']
          print('depth',depth.shape)
          print('extrinsics',extrinsics.shape)
          print('intrinsics',intrinsics.shape)
          print(f"Keys 列表: {list(data.keys())}")
        except:
          print("error")
          continue
        

    else:
        print("状态: [缺失] 尚未处理或路径错误")
