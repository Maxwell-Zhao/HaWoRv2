import os
import json
import argparse
import shutil
import time
import numpy as np
import torch
from PIL import ImageFile # 新增：容错处理
from depth_anything_3.services.inference_service import InferenceService
from depth_anything_3.services.input_handlers import VideoHandler, InputHandler, parse_export_feat

# 核心配置：允许读取截断图片，解决网络抖动或解帧不全导致的报错
ImageFile.LOAD_TRUNCATED_IMAGES = True 

def is_video_finished(export_dir):
    """判断远程盘是否已经存在推理结果"""
    npz_path = os.path.join(export_dir, "exports/mini_npz/results.npz")
    return os.path.exists(npz_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=str, default='/mnt/rynnbot_shanghai/haoyu/Depth-Anything-3/egodex.json')
    parser.add_argument("--slice", type=int, default=20)
    parser.add_argument("--id", type=int, default=0)
    args = parser.parse_args()

    # --- 远程路径 (最终存储) ---
    output_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/EgoDex"
    model_dir = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
    
    # --- 本地路径 (中转缓存，速度的关键) ---
    # 建议设为本地 SSD 目录，如 /tmp 或 /scratch
    local_temp_root = "/tmp/da3_egodex_work"

    device = "cuda"
    export_format = "mini_npz"
    process_fps = 30 
    process_res = 392 # 建议 392 平衡精度与速度，若必须最高精度可改回 504

    service = InferenceService(model_dir, device)
    export_feat_layers = parse_export_feat("")

    with open(args.meta, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    total = len(all_data)
    shard_size = int(np.ceil(total / args.slice))
    current_shard = all_data[args.id * shard_size : (args.id + 1) * shard_size]
    shard_total = len(current_shard)

    print(f"Shard {args.id}: 待处理视频总数 {shard_total}")

    for count, item in enumerate(current_shard, 1):
        video_abs_path = item.strip('"') # 确保路径干净
        
        # 1. 提取相对层级 (sub_dir)
        keyword = "egodex_unzipped/"
        if keyword in video_abs_path:
            rel_path = video_abs_path.split(keyword)[-1]
        else:
            rel_path = os.path.basename(video_abs_path)
            
        sub_dir = os.path.splitext(rel_path)[0]
        final_export_dir = os.path.join(output_root, sub_dir)

        # 2. 检查断点续跑 (远程盘)
        if is_video_finished(final_export_dir):
            # print(f"[{count}/{shard_total}] 跳过已完成: {sub_dir}")
            continue

        if not os.path.exists(video_abs_path):
            print(f"警告: 视频文件不存在 {video_abs_path}")
            continue

        # 3. 准备本地工作目录
        # 使用 shard id 区分，防止多进程冲突
        video_id_safe = sub_dir.replace('/', '_')
        local_work_dir = os.path.join(local_temp_root, f"shard_{args.id}", video_id_safe)
        shutil.rmtree(local_work_dir, ignore_errors=True)
        os.makedirs(local_work_dir, exist_ok=True)

        print(f"\n[{time.strftime('%H:%M:%S')}] [进度: {count}/{shard_total}] 正在处理: {sub_dir}")

        try:
            # A. 在本地硬盘提帧 (极速且物理隔离网络延迟)
            image_files = VideoHandler.process(video_abs_path, local_work_dir, fps=process_fps)

            # B. 在本地执行推理 (读写都在 SSD，彻底解决结果保存报错)
            service.run_local_inference(
                image_paths=image_files,
                export_dir=local_work_dir,
                export_format=export_format,
                process_res=process_res,
                process_res_method="upper_bound_resize",
                export_feat_layers=export_feat_layers,
                use_ray_pose=False, # 强烈建议设为 False 以大幅提速，除非你必须解算相机轨迹
                conf_thresh_percentile=40,
                num_max_points=200_000, # 即使不导出 glb，减少采样点也能加速内部逻辑
                show_cameras=False
            )
            
            # C. 推理成功后，将结果文件夹同步到远程共享盘
            os.makedirs(final_export_dir, exist_ok=True)
            local_export_path = os.path.join(local_work_dir, "exports")
            final_export_path = os.path.join(final_export_dir, "exports")
            
            if os.path.exists(final_export_path):
                shutil.rmtree(final_export_path)
            
            # 使用 move 操作，将本地结果“瞬移”到远程盘，减少碎文件写入次数
            shutil.move(local_export_path, final_export_path)
            
            print(f"✅ 成功完成并同步: {sub_dir}")

        except Exception as e:
            print(f"❌ 处理失败 {sub_dir}: {str(e)}")
            # 失败时清理远程盘，防止续跑逻辑误判为已完成
            shutil.rmtree(final_export_dir, ignore_errors=True)
            continue
        finally:
            # D. 核心：无论成功失败，必须清理本地 SSD，防止 33w 视频塞满硬盘
            shutil.rmtree(local_work_dir, ignore_errors=True)

    print(f"Shard {args.id} 任务全部结束。")
