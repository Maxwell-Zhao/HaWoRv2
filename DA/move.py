import os
import json
import shutil

# --- 路径配置 ---
meta_path = '/mnt/rynnbot_hangzhou/haoyu/beihang_new/data/metadata/dataset.jsonl'
video_src_root = "/mnt/rynnbot_hangzhou/haoyu/beihang_new/data/videos_out/videos"
depth_src_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/Youtube"

# 目标路径
example_video_dst = "/mnt/rynnbot_shanghai/haoyu/Depth-Anything-3/example/video/"
example_da3_dst = "/mnt/rynnbot_shanghai/haoyu/Depth-Anything-3/example/da3/"

# 确保目标目录存在
os.makedirs(example_video_dst, exist_ok=True)
os.makedirs(example_da3_dst, exist_ok=True)

# 1. 读取前100条元数据
all_data = []
with open(meta_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            all_data.append(json.loads(line))
            if len(all_data) >= 100:
                break

print(f"开始搬运前 {len(all_data)} 条数据...")

for i, item in enumerate(all_data, 1):
    video_rel_path = item['video']
    sub_dir = video_rel_path.replace('.mp4', '')
    
    # --- A. 搬运原始视频 (复制) ---
    src_video_path = os.path.join(video_src_root, video_rel_path)
    # 视频直接放在 video 根目录下，或者保留子目录结构，这里建议直接放根目录方便查看
    dst_video_path = os.path.join(example_video_dst, os.path.basename(video_rel_path))
    
    if os.path.exists(src_video_path):
        if not os.path.exists(dst_video_path):
            shutil.copy2(src_video_path, dst_video_path)
            print(f"[{i}] 已复制视频: {os.path.basename(video_rel_path)}")
    else:
        print(f"[{i}] 警告: 原始视频不存在 {src_video_path}")

    # --- B. 搬运推理结果 (移动或复制) ---
    src_depth_path = os.path.join(depth_src_root, sub_dir)
    dst_depth_path = os.path.join(example_da3_dst, sub_dir)
    
    if os.path.exists(src_depth_path):
        # 如果目标已存在，先删除旧的
        if os.path.exists(dst_depth_path):
            shutil.rmtree(dst_depth_path)
        
        # 确保父级目录存在 (处理 nested 结构)
        os.makedirs(os.path.dirname(dst_depth_path), exist_ok=True)
        
        # 使用 copytree 比较稳妥，或者 move
        shutil.copytree(src_depth_path, dst_depth_path)
        print(f"[{i}] 已同步推理结果: {sub_dir}")
    else:
        print(f"[{i}] 警告: 未找到推理结果目录 {src_depth_path}")

print("\n搬运完成！")
print(f"视频位于: {example_video_dst}")
print(f"推理结果位于: {example_da3_dst}")

