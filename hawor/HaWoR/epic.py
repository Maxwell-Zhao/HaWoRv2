import json
import os
import numpy as np

metadata_path = "/mnt/damovl/yumingj/robotics_data/EPIC_KITCHENS_videos/short_cap_v1.json"
video_root = "/mnt/rynnbot_hangzhou/haoyu/beihang_new/data/videos_out/videos"
output_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/EpicKitchens"
local_temp_root = "/tmp/da3_epic_process"

all_data = []
with open(metadata_path, 'r', encoding='utf-8') as f:
    all_data = json.load(f)

for count, item in enumerate(all_data, 1):
    video_abs_path = item.get('path') or (item['video'].get('path') if isinstance(item.get('video'), dict) else None)
    print('video_abs_path',video_abs_path)
    keyword = "split_videos/"
    rel_path = video_abs_path.split(keyword)[-1] if keyword in video_abs_path else os.path.basename(video_abs_path)
    sub_dir = os.path.splitext(rel_path)[0]
    final_export_dir = os.path.join(output_root, sub_dir)

    depth_npz_path = os.path.join(final_export_dir, "exports/mini_npz/results.npz")
    print('depth_npz_path',depth_npz_path)
    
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
