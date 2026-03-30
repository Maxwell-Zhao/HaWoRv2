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

ImageFile.LOAD_TRUNCATED_IMAGES = True 

def is_video_finished(export_dir):
    npz_path = os.path.join(export_dir, "exports/mini_npz/results.npz")
    return os.path.exists(npz_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=str, default='/mnt/rynnbot_hangzhou/haoyu/beihang_new/data/metadata/dataset.jsonl')
    parser.add_argument("--slice", type=int, default=30)
    parser.add_argument("--id", type=int, default=0)
    parser.add_argument("--reset_failed", action="store_true", help="是否清除之前崩溃留下的残余文件夹")
    args = parser.parse_args()

    video_root = "/mnt/rynnbot_hangzhou/haoyu/beihang_new/data/videos_out/videos"
    output_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/Youtube"
    model_dir = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"

    local_temp_root = "/tmp/da3_process"
    
    device = "cuda"
    export_format = "mini_npz"
    process_fps = 30
    process_res = 392

    service = InferenceService(model_dir, device)
    export_feat_layers = parse_export_feat("")

    all_data = []
    with open(args.meta, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                all_data.append(json.loads(line))
    
    total = len(all_data)
    shard_size = int(np.ceil(total / args.slice))
    current_shard = all_data[args.id * shard_size : (args.id + 1) * shard_size]

    print(f"Shard {args.id}: 待处理视频数 {len(current_shard)}")
    shard_total = len(current_shard)


    for count, item in enumerate(current_shard, 1):
        video_rel_path = item['video']
        video_abs_path = os.path.join(video_root, video_rel_path)
        
        sub_dir = video_rel_path.replace('.mp4', '')
        final_export_dir = os.path.join(output_root, sub_dir)

        # 1. 检查结果是否已在远程盘
        if is_video_finished(final_export_dir):
            continue
        if not os.path.exists(video_abs_path):
            print(f"警告: 视频不存在 {video_abs_path}")
            continue

        # 2. 为当前视频创建本地唯一工作目录（SSD）
        # 将 sub_dir 中的斜杠换成下划线，防止多层目录混乱
        video_id_safe = sub_dir.replace('/', '_')
        local_work_dir = os.path.join(local_temp_root, f"id_{args.id}", video_id_safe)
        
        # 清理旧的本地残留
        shutil.rmtree(local_work_dir, ignore_errors=True)
        os.makedirs(local_work_dir, exist_ok=True)

        print(f"\n[{time.strftime('%H:%M:%S')}] [进度: {count}/{shard_total}]")
        print(f"正在处理: {video_rel_path}")

        try:
            # 3. 在本地硬盘进行解帧（极速，且不会出现截断错误）
            image_files = VideoHandler.process(video_abs_path, local_work_dir, fps=process_fps)
            
            # 4. 运行推理（从本地硬盘读取图片，写入结果到本地硬盘）
            service.run_local_inference(
                image_paths=image_files,
                export_dir=local_work_dir,
                export_format=export_format,
                process_res=process_res,
                process_res_method="lower_bound_resize", # README 推荐提速项
                export_feat_layers=export_feat_layers,
                use_ray_pose=False, # 提速核心， README 建议关闭
                conf_thresh_percentile=40,
                num_max_points=200_000,
                show_cameras=False
            )
            
            # 5. 处理完成后，只把最终的 exports 移动到远程盘 /mnt
            os.makedirs(final_export_dir, exist_ok=True)
            local_export_path = os.path.join(local_work_dir, "exports")
            final_export_path = os.path.join(final_export_dir, "exports")
            
            if os.path.exists(final_export_path):
                shutil.rmtree(final_export_path)
            
            # 将本地结果一次性搬运到远程盘
            shutil.move(local_export_path, final_export_path)

            print(f"成功完成并同步: {sub_dir}")

        except Exception as e:
            print(f"处理失败 {sub_dir}: {str(e)}")
            # 失败时清理远程盘，防止 is_video_finished 误判
            shutil.rmtree(final_export_dir, ignore_errors=True)
            continue
        finally:
            # 6. 无论成功失败，必须清理本地 SSD，防止空间爆满
            shutil.rmtree(local_work_dir, ignore_errors=True)