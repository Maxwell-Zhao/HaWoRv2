import os
import json
import argparse
import shutil
import time
import numpy as np
import torch
import gc # 新增：垃圾回收
from PIL import ImageFile
from depth_anything_3.services.inference_service import InferenceService
from depth_anything_3.services.input_handlers import VideoHandler, InputHandler, parse_export_feat

ImageFile.LOAD_TRUNCATED_IMAGES = True 

def is_video_finished(export_dir):
    npz_path = os.path.join(export_dir, "exports/mini_npz/results.npz")
    return os.path.exists(npz_path)

def merge_npz_files(chunk_dirs, final_npz_path, expected_chunks):
    combined_data = {}
    valid_files_count = 0
    
    for i, chunk_dir in enumerate(chunk_dirs):
        possible_paths = [
            os.path.join(chunk_dir, "mini_npz/results.npz"),
            os.path.join(chunk_dir, "exports/mini_npz/results.npz"),
            os.path.join(chunk_dir, "results.npz")
        ]
        
        npz_file = None
        # 增加重试机制，等待文件从缓存刷入磁盘
        max_retries = 5
        for retry in range(max_retries):
            for p in possible_paths:
                if os.path.exists(p) and os.path.getsize(p) > 500: # npz通常不会小于500字节
                    npz_file = p
                    break
            if npz_file:
                break
            print(f"  ⏳ 等待分段 {i} 的文件写入磁盘 (尝试 {retry+1}/{max_retries})...")
            time.sleep(2) # 等待2秒后再试
        
        if not npz_file:
            print(f"  ❌ 错误: 分段 {i} 彻底丢失有效文件")
            return False
            
        try:
            # 尝试打开文件以验证是否是完整的 ZIP
            with np.load(npz_file, allow_pickle=True) as data:
                files = data.files
                if not files:
                    raise ValueError("Empty npz file")
                    
                for key in files:
                    val = data[key]
                    if key not in combined_data:
                        combined_data[key] = []
                    combined_data[key].append(val)
                valid_files_count += 1
        except Exception as e:
            print(f"  ❌ 读取 {npz_file} 失败 (损坏): {e}")
            return False # 关键：只要一个分段坏了，就返回失败，避免产出残缺数据
    
    if valid_files_count != expected_chunks:
        print(f"  ❌ 预期分段数 {expected_chunks} 与实际找到的分段数 {valid_files_count} 不符")
        return False

    # 合并数组
    final_data = {}
    for key in combined_data:
        try:
            if isinstance(combined_data[key][0], np.ndarray) and combined_data[key][0].ndim > 0:
                final_data[key] = np.concatenate(combined_data[key], axis=0)
            else:
                final_data[key] = combined_data[key][0]
        except Exception as e:
            final_data[key] = combined_data[key][0]

    os.makedirs(os.path.dirname(final_npz_path), exist_ok=True)
    np.savez_compressed(final_npz_path, **final_data)
    return True

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=str, default='/mnt/rynnbot_hangzhou/MEDIA/ego-ex4d_data/ego/ego_undistorted_videos.json')
    parser.add_argument("--slice", type=int, default=1)
    parser.add_argument("--id", type=int, default=0)
    parser.add_argument("--chunk_size", type=int, default=300, help="每批次处理的最大帧数，防止OOM")
    args = parser.parse_args()

    output_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/Egoexo4D"
    # model_dir = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
    model_dir = "/mnt/rynnbot_shanghai/haoyu/Depth-Anything-3/depth-anything/DA3NESTED-GIANT-LARGE-1.1"
    # local_temp_root = "/tmp/da3_Egoexo4D_process"
    local_temp_root = "/mnt/rynnbot_shanghai/haoyu/tmp_process" 

    device = "cuda"
    export_format = "mini_npz"
    process_fps = 30 
    process_res = 504

    service = InferenceService(model_dir, device)
    export_feat_layers = parse_export_feat("")

    with open(args.meta, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    total = len(all_data)
    shard_size = int(np.ceil(total / args.slice))
    current_shard = all_data[args.id * shard_size : (args.id + 1) * shard_size]
    shard_total = len(current_shard)

    for count, item in enumerate(current_shard, 1):
        if isinstance(item, str):
            video_abs_path = item
        else:
            video_abs_path = item.get('path') or (item['video'].get('path') if isinstance(item.get('video'), dict) else None)
        
        if not video_abs_path: 
            print(f"⚠️ 跳过无效数据: {item}")
            continue
        
        keyword = "takes/"
        rel_path = video_abs_path.split(keyword)[-1] if keyword in video_abs_path else os.path.basename(video_abs_path)
        sub_dir = os.path.splitext(rel_path)[0]
        final_export_dir = os.path.join(output_root, sub_dir)

        if is_video_finished(final_export_dir):
            continue

        local_work_dir = os.path.join(local_temp_root, f"shard_{args.id}", sub_dir.replace('/', '_'))
        shutil.rmtree(local_work_dir, ignore_errors=True)
        os.makedirs(local_work_dir, exist_ok=True)

        print(f"\n[{time.strftime('%H:%M:%S')}] [进度: {count}/{shard_total}] 处理: {sub_dir}")

        try:
            # 1. 解帧
            image_files = VideoHandler.process(video_abs_path, local_work_dir, fps=process_fps)
            num_frames = len(image_files)
            
            chunk_dirs = []
            # 2. 分段推理
            for i in range(0, num_frames, args.chunk_size):
                chunk = image_files[i : i + args.chunk_size]
                chunk_idx = i // args.chunk_size
                chunk_dir = os.path.join(local_work_dir, f"chunk_{chunk_idx}")
                os.makedirs(chunk_dir, exist_ok=True)
                
                print(f"  -> 处理分段 {chunk_idx}: {len(chunk)} 帧")
                
                service.run_local_inference(
                    image_paths=chunk,
                    export_dir=chunk_dir,
                    export_format=export_format,
                    process_res=process_res,
                    process_res_method="upper_bound_resize",
                    export_feat_layers=export_feat_layers,
                    use_ray_pose=False,
                    conf_thresh_percentile=40,
                    num_max_points=200_000,
                    show_cameras=False
                )
                chunk_dirs.append(chunk_dir)
                
                # 显存清理
                torch.cuda.empty_cache()
                gc.collect()

            # 3. 合并所有分段的 npz
            final_local_npz = os.path.join(local_work_dir, "exports/mini_npz/results.npz")
            success = merge_npz_files(chunk_dirs, final_local_npz, expected_chunks=len(chunk_dirs))

            if success:
                # 4. 同步到远程
                final_remote_dir = os.path.join(final_export_dir, "exports/mini_npz")
                os.makedirs(final_remote_dir, exist_ok=True)
                # 使用 shutil.copy2 + os.remove 代替 move 跨挂载点更稳妥
                shutil.copy2(final_local_npz, os.path.join(final_remote_dir, "results.npz"))
                print(f"✅ 成功完成并合并: {sub_dir}")
            else:
                # 如果合并失败，抛出异常进入 catch 块清理目录
                raise RuntimeError(f"Merge failed for {sub_dir}")

        except Exception as e:
            print(f"❌ 处理失败 {sub_dir}: {str(e)}")
            shutil.rmtree(final_export_dir, ignore_errors=True)
        finally:
            shutil.rmtree(local_work_dir, ignore_errors=True)

    print(f"Shard {args.id} 任务全部结束。")

