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
    parser.add_argument("--meta", type=str, default='/mnt/rynnbot_shanghai/haoyu/flow-data/ptlflow/robocoin.json')
    parser.add_argument("--slice", type=int, default=30)
    parser.add_argument("--id", type=int, default=0)
    parser.add_argument("--reset_failed", action="store_true", help="是否清除之前崩溃留下的残余文件夹")
    args = parser.parse_args()

    video_root = "/mnt/rynnbot_hangzhou/haoyu/beihang_new/data/videos_out/videos"
    output_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/robocoin"
    model_dir = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"

    local_temp_root = "/tmp/da3_process"
    
    device = "cuda"
    export_format = "mini_npz"
    process_fps = 30
    process_res = 392

    service = InferenceService(model_dir, device)
    export_feat_layers = parse_export_feat("")

    with open(args.meta, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    total = len(all_data)
    shard_size = int(np.ceil(total / args.slice))
    current_shard = all_data[args.id * shard_size : (args.id + 1) * shard_size]

    print(f"Shard {args.id}: 待处理视频数 {len(current_shard)}")
    shard_total = len(current_shard)


    for count, item in enumerate(current_shard, 1):
        video_abs_path = item

        keyword = "RoboCOIN/"
        if keyword in video_abs_path:
            rel_path = video_abs_path.split(keyword)[-1]
        sub_dir = os.path.splitext(rel_path)[0]
        final_export_dir = os.path.join(output_root, sub_dir)
   
        if is_video_finished(final_export_dir):
            continue
        if not os.path.exists(video_abs_path):
            print(f"警告: 视频不存在 {video_abs_path}")
            continue

        video_id_safe = sub_dir.replace('/', '_')
        local_work_dir = os.path.join(local_temp_root, f"id_{args.id}", video_id_safe)
        
        shutil.rmtree(local_work_dir, ignore_errors=True)
        os.makedirs(local_work_dir, exist_ok=True)

        print(f"\n[{time.strftime('%H:%M:%S')}] [进度: {count}/{shard_total}]")
        print(f"正在处理: {video_abs_path}")

        try:
            # 3. 在本地硬盘进行解帧（极速，且不会出现截断错误）
            # image_files = VideoHandler.process(video_abs_path, local_work_dir, fps=process_fps)
            # 1. 准备本地目录
            shutil.rmtree(local_work_dir, ignore_errors=True)
            os.makedirs(local_work_dir, exist_ok=True)

            print(f"\n[{time.strftime('%H:%M:%S')}] [进度: {count}/{shard_total}]")
            print(f"正在处理: {video_abs_path}")

            # === 替换开始：使用系统 ffmpeg 直接解帧到本地目录 ===
            # 这会强制使用 CPU 软件解码 AV1，避开硬件加速报错
            print("正在调用 FFmpeg 进行软件解码提取帧...")
            # %06d.jpg 生成 000001.jpg, 000002.jpg ...
            extract_cmd = [
                'ffmpeg', '-hide_banner', '-loglevel', 'error', 
                '-i', video_abs_path, 
                '-vf', f'fps={process_fps}', 
                '-q:v', '2', # 质量参数，2代表高质量
                os.path.join(local_work_dir, "%06d.jpg")
            ]
            import subprocess
            subprocess.run(extract_cmd, check=True)

            # 获取解帧后的图片路径列表，并按名称排序
            import glob
            image_files = sorted(glob.glob(os.path.join(local_work_dir, "*.jpg")))
            
            if not image_files:
                raise Exception("FFmpeg 未能提取到任何帧，请检查视频文件是否损坏。")
            
            print(f"提取完成，共 {len(image_files)} 帧")
            # === 替换结束 ===
            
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