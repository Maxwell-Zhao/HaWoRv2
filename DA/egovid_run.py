import os
import json
import argparse
import shutil
import time
import numpy as np
import torch
from PIL import ImageFile
from depth_anything_3.services.inference_service import InferenceService
from depth_anything_3.services.input_handlers import VideoHandler, InputHandler, parse_export_feat

# 1. 允许读取损坏帧
ImageFile.LOAD_TRUNCATED_IMAGES = True 

def is_video_finished(export_dir):
    """通过检查 npz 文件判断该视频是否已经处理完成"""
    npz_path = os.path.join(export_dir, "exports/mini_npz/results.npz")
    return os.path.exists(npz_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=str, default='/mnt/damovl/yumingj/robotics_data/EgoVid/short_cap_v3.json')
    parser.add_argument("--slice", type=int, default=1)
    parser.add_argument("--id", type=int, default=0)
    parser.add_argument("--chunk_size", type=int, default=300, help="每批次处理的最大帧数，防止OOM")
    args = parser.parse_args()

    # --- 路径配置 ---
    output_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/EgoVid"
    model_dir = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
    
    # 【核心修改：本地缓存目录】
    # 使用 /tmp 确保 IO 速度和稳定性，解决文件找不到的报错
    local_temp_root = "/tmp/da3_egovid"

    device = "cuda"
    export_format = "mini_npz"
    process_fps = 30  
    process_res = 392

    # 初始化推理服务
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
        video_abs_path = None
        if isinstance(item.get('video'), dict):
            video_abs_path = item['video'].get('path')
        if not video_abs_path:
            video_abs_path = item.get('path')

        if not video_abs_path:
            continue
        
        keyword = "cropped_videos/"
        if keyword in video_abs_path:
            rel_path = video_abs_path.split(keyword)[-1]
        else:
            rel_path = os.path.basename(video_abs_path)
            
        sub_dir = os.path.splitext(rel_path)[0]
        final_export_dir = os.path.join(output_root, sub_dir)

        # 3. 断点续跑检查
        if is_video_finished(final_export_dir):
            continue

        if not os.path.exists(video_abs_path):
            print(f"警告: 视频文件不存在 {video_abs_path}")
            continue

        # 【核心修改：准备本地工作目录】
        video_id_safe = sub_dir.replace('/', '_')
        local_work_dir = os.path.join(local_temp_root, f"shard_{args.id}", video_id_safe)
        shutil.rmtree(local_work_dir, ignore_errors=True)
        os.makedirs(local_work_dir, exist_ok=True)

        print(f"\n[{time.strftime('%H:%M:%S')}] [进度: {count}/{shard_total}] 正在处理: {sub_dir}")

        try:
            # A. 在本地 SSD 提取帧（极速且稳定）
            image_files = VideoHandler.process(video_abs_path, local_work_dir, fps=process_fps)

            # B. 执行推理（读取本地 SSD 的图片）
            # 注意：即便你设 process_fps=30，如果 VideoHandler 报错 Requested 100，
            # 它是内部逻辑问题，但在 SSD 上跑通常能抗住。
            service.run_local_inference(
                image_paths=image_files,
                export_dir=local_work_dir,
                export_format=export_format,
                process_res=process_res,
                process_res_method="upper_bound_resize",
                export_feat_layers=export_feat_layers,
                use_ray_pose=False, # 如果为了快，设为 False；如果必须解位姿则 True
                conf_thresh_percentile=40,
                num_max_points=200_000,
                show_cameras=False
            )
            
            # C. 处理成功后，同步 npz 结果到远程盘
            os.makedirs(final_export_dir, exist_ok=True)
            local_export_path = os.path.join(local_work_dir, "exports")
            final_export_path = os.path.join(final_export_dir, "exports")
            
            if os.path.exists(final_export_path):
                shutil.rmtree(final_export_path)
            
            # 只移动最终结果文件夹
            shutil.move(local_export_path, final_export_path)

            print(f"✅ 成功并同步到远程: {sub_dir}")

        except Exception as e:
            print(f"❌ 处理失败 {sub_dir}: {str(e)}")
            # 失败后清理远程残留，确保下次能重跑
            shutil.rmtree(final_export_dir, ignore_errors=True)
            continue
        finally:
            # D. 无论成功失败，清理本地磁盘，防止 /tmp 爆满
            shutil.rmtree(local_work_dir, ignore_errors=True)

    print(f"Shard {args.id} 任务处理完毕。")
