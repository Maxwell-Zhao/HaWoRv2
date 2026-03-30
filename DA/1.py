import os
import json
import argparse
from tqdm import tqdm

def check_pairs():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=str, default='/mnt/damovl/yumingj/robotics_data/SomethingSomethingv2/short_cap_v1.json')
    parser.add_argument("--output_root", type=str, default="/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/ssv")
    parser.add_argument("--save_json", type=str, default="ssv_paired.json") # 修改了默认文件名
    args = parser.parse_args()

    if not os.path.exists(args.meta):
        print(f"错误: 找不到元数据文件 {args.meta}")
        return

    with open(args.meta, 'r', encoding='utf-8') as f:
        all_data = json.load(f)

    # 最终保存的配对列表
    paired_data_list = []
    
    # 用于计数
    total_count = len(all_data)
    missing_count = 0
    miss_video = []

    print(f"开始检查共 {total_count} 条数据...")

    for item in tqdm(all_data):
        video_abs_path = item.get('path')
        if not video_abs_path and isinstance(item.get('video'), dict):
            video_abs_path = item['video'].get('path')

        if not video_abs_path:
            continue

        # 2. 转换出深度图对应的 npz 路径
        keyword = "cropped_videos/"
        if keyword in video_abs_path:
            rel_path = video_abs_path.split(keyword)[-1]
        else:
            rel_path = os.path.basename(video_abs_path)
            
        sub_dir = os.path.splitext(rel_path)[0]
        npz_path = os.path.join(args.output_root, sub_dir, "exports/mini_npz/results.npz")

        if os.path.exists(video_abs_path) and os.path.exists(npz_path):
            paired_data_list.append({
                "video": video_abs_path,
                "depth": npz_path,
                "caption": item.get('caption', "") 
            })
        else:
            missing_count += 1
            miss_video.append(video_abs_path)

    # 4. 导出 JSON (纯列表格式)
    with open(args.save_json, 'w', encoding='utf-8') as f:
        json.dump(paired_data_list, f, indent=4, ensure_ascii=False)

    print(f"\n检查完成!")
    print(f"原始总数: {total_count}")
    print(f"配对成功: {len(paired_data_list)}")
    print(f"缺失(已剔除): {missing_count}")
    print(f"纯路径配对文件已保存至: {args.save_json}")
    print('miss_video',miss_video)

if __name__ == '__main__':
    check_pairs()

