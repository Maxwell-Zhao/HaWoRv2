import os
import json
import argparse
import shutil
import time
import numpy as np
import torch
from depth_anything_3.services.inference_service import InferenceService
from depth_anything_3.services.input_handlers import VideoHandler, InputHandler, parse_export_feat
import gc 

def merge_npz_files(chunk_dirs, final_npz_path):
    combined_data = {}
    
    for i, chunk_dir in enumerate(chunk_dirs):
        npz_file = os.path.join(chunk_dir, "exports/mini_npz/results.npz")
        if not os.path.exists(npz_file):
            continue
            
        with np.load(npz_file, allow_pickle=True) as data:
            for key in data.files:
                val = data[key]
                if key not in combined_data:
                    combined_data[key] = []
                combined_data[key].append(val)
    
    if not combined_data:
        return False

    final_data = {}
    for key in combined_data:
        try:
            final_data[key] = np.concatenate(combined_data[key], axis=0)
        except Exception:
            final_data[key] = combined_data[key][0]

    os.makedirs(os.path.dirname(final_npz_path), exist_ok=True)
    np.savez_compressed(final_npz_path, **final_data)
    return True

def is_video_finished(export_dir):
    npz_path = os.path.join(export_dir, "exports/mini_npz/results.npz")
    return os.path.exists(npz_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=str, default='/mnt/damovl/yumingj/robotics_data/SomethingSomethingv2/short_cap_v1.json')
    parser.add_argument("--slice", type=int, default=1)
    parser.add_argument("--id", type=int, default=0)
    parser.add_argument("--chunk_size", type=int, default=300, help="每批次处理的最大帧数，防止OOM")
    args = parser.parse_args()

    output_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/ssv"
    model_dir = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
    local_temp_root = "/tmp/da3_ssv2_process"
    
    device = "cuda"
    export_format = "mini_npz"
    process_fps = 30 
    process_res = 392

    # 初始化服务
    service = InferenceService(model_dir, device)
    export_feat_layers = parse_export_feat("")

    # --- 加载数据 ---
    with open(args.meta, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    total = len(all_data)
    shard_size = int(np.ceil(total / args.slice))
    current_shard = all_data[args.id * shard_size : (args.id + 1) * shard_size]
    shard_total = len(current_shard)

    print(f"Shard {args.id}: 待处理视频总数 {shard_total}")

    for count, item in enumerate(current_shard, 1):
        # 1. 【核心修改】鲁棒地提取视频绝对路径
        video_abs_path = item.get('path') # 尝试直接从第一层拿 path
        
        # 兼容性备选：如果是嵌套在 video 里的旧格式
        if not video_abs_path and isinstance(item.get('video'), dict):
            video_abs_path = item['video'].get('path')

        if not video_abs_path:
            print(f"跳过：无法在数据项中找到路径。内容: {item}")
            continue
        
        keyword = "cropped_videos/"
        if keyword in video_abs_path:
            rel_path = video_abs_path.split(keyword)[-1]
        else:
            # 如果没找到关键词，则取文件名
            rel_path = os.path.basename(video_abs_path)
            
        sub_dir = os.path.splitext(rel_path)[0] # 去掉后缀
        final_export_dir = os.path.join(output_root, sub_dir)

        # 3. 断点续跑检查
        if is_video_finished(final_export_dir):
            # print(f"[{count}/{shard_total}] 跳过已完成: {sub_dir}")
            continue

        if not os.path.exists(video_abs_path):
            print(f"警告: 视频文件不存在 {video_abs_path}")
            continue

        print(f"\n[{time.strftime('%H:%M:%S')}] [进度: {count}/{shard_total}] 正在处理: {sub_dir}")

        try:
            # 清理残留目录并重新创建
            if os.path.exists(final_export_dir):
                shutil.rmtree(final_export_dir, ignore_errors=True)
            os.makedirs(final_export_dir, exist_ok=True)

            # A. 提取帧
            image_files = VideoHandler.process(video_abs_path, final_export_dir, fps=process_fps)

            # B. 执行推理
            service.run_local_inference(
                image_paths=image_files,
                export_dir=final_export_dir,
                export_format=export_format,
                process_res=process_res,
                process_res_method="upper_bound_resize",
                export_feat_layers=export_feat_layers,
                use_ray_pose=True,
                conf_thresh_percentile=40,
                num_max_points=1_000_000,
                show_cameras=True
            )
            
            # C. 清理提取的图片和预览图，节省 OSS/磁盘空间
            shutil.rmtree(os.path.join(final_export_dir, "input_images"), ignore_errors=True)
            shutil.rmtree(os.path.join(final_export_dir, "depth_vis"), ignore_errors=True)

            print(f"✅ 成功完成: {sub_dir}")

        except Exception as e:
            print(f"❌ 处理失败 {sub_dir}: {str(e)}")
            continue

    print(f"Shard {args.id} 任务全部结束。")
