import os
import json
import argparse
import shutil
import time
import numpy as np
import torch
from depth_anything_3.services.inference_service import InferenceService
from depth_anything_3.services.input_handlers import VideoHandler, InputHandler, parse_export_feat

def is_video_finished(export_dir):
    """通过检查 npz 文件判断该视频是否已经处理完成"""
    npz_path = os.path.join(export_dir, "exports/mini_npz/results.npz")
    return os.path.exists(npz_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=str, default='/mnt/damovl/yumingj/robotics_data/HowTo100M/short_cap_v1.json')
    parser.add_argument("--slice", type=int, default=1)
    parser.add_argument("--id", type=int, default=0)
    args = parser.parse_args()

    # --- 路径配置 ---
    output_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/HowTo100M"
    model_dir = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
    
    device = "cuda"
    export_format = "mini_npz-glb"
    process_fps = 100 
    process_res = 504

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
        # 1. 适配 HowTo100M 的 JSON 结构
        video_abs_path = item.get('path')
        
        # 兼容性冗余检查
        if not video_abs_path and isinstance(item.get('video'), dict):
            video_abs_path = item['video'].get('path')

        if not video_abs_path:
            print(f"跳过：数据项格式不匹配 {item}")
            continue
        
        # 2. 提取层级路径 (sub_dir)
        # 输入示例: /mnt/.../split_clips_split/split_21/batch_10/folder_13/jwQ3NrZISiU_71.mp4
        keyword = "split_clips_split/"
        if keyword in video_abs_path:
            rel_path = video_abs_path.split(keyword)[-1]
        else:
            rel_path = os.path.basename(video_abs_path)
            
        sub_dir = os.path.splitext(rel_path)[0]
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
            # 清理未完成的残留
            if os.path.exists(final_export_dir):
                shutil.rmtree(final_export_dir, ignore_errors=True)
            os.makedirs(final_export_dir, exist_ok=True)

            # A. 提取帧
            image_files = VideoHandler.process(video_abs_path, final_export_dir, fps=process_fps)

            # B. 推理并保存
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
            
            # C. 清理临时大文件
            shutil.rmtree(os.path.join(final_export_dir, "input_images"), ignore_errors=True)
            shutil.rmtree(os.path.join(final_export_dir, "depth_vis"), ignore_errors=True)

            print(f"✅ 成功完成: {sub_dir}")

        except Exception as e:
            print(f"❌ 处理失败 {sub_dir}: {str(e)}")
            continue

    print(f"Shard {args.id} 任务处理完毕。")
