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
import gc
import subprocess

ImageFile.LOAD_TRUNCATED_IMAGES = True 

def wait_for_file_stable(path, timeout=60):
    """等待文件生成并确保其大小不再变化且可以被读取"""
    start_time = time.time()
    last_size = -1
    
    while time.time() - start_time < timeout:
        if os.path.exists(path):
            current_size = os.path.getsize(path)
            if current_size > 0:
                if current_size == last_size:
                    # 尝试打开校验一下
                    try:
                        with np.load(path) as _:
                            return True
                    except:
                        pass # 还在写，或者损坏
                last_size = current_size
        time.sleep(2) # 每2秒检查一次
    return False

def merge_npz_files(chunk_dirs, final_npz_path):
    """合并多个分段处理的 npz 文件，增加健壮性校验"""
    all_data = {}
    valid_chunks_count = 0
    
    for chunk_path in chunk_dirs:
        if not os.path.exists(chunk_path):
            print(f"  [跳过] 文件不存在: {chunk_path}")
            continue
            
        if os.path.getsize(chunk_path) == 0:
            print(f"  [跳过] 文件大小为0 (损坏): {chunk_path}")
            continue

        try:
            # 使用 mmap 模式尝试打开，减少内存压力并校验格式
            with np.load(chunk_path, allow_pickle=True) as data:
                if len(data.files) == 0:
                    print(f"  [跳过] 文件中没有数据: {chunk_path}")
                    continue
                    
                for key in data.files:
                    if key not in all_data:
                        all_data[key] = []
                    all_data[key].append(data[key])
                valid_chunks_count += 1
        except Exception as e:
            print(f"  [错误] 无法读取文件 {chunk_path}: {e}")
            continue
    
    if not all_data:
        raise ValueError("没有任何有效的分段数据可以合并！")

    print(f"  -> 成功合并 {valid_chunks_count} 个分段")
    # 将列表中的数组连接起来
    final_data = {k: np.concatenate(v, axis=0) for k, v in all_data.items()}
    os.makedirs(os.path.dirname(final_npz_path), exist_ok=True)
    np.savez_compressed(final_npz_path, **final_data)


def is_video_finished(export_dir):
    npz_path = os.path.join(export_dir, "exports/mini_npz/results.npz")
    return os.path.exists(npz_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=str, default='/mnt/rynnbot_shanghai/haoyu/flow-data/ptlflow/RDT.json')
    parser.add_argument("--slice", type=int, default=30)
    parser.add_argument("--id", type=int, default=0)
    parser.add_argument("--reset_failed", action="store_true", help="是否清除之前崩溃留下的残余文件夹")
    args = parser.parse_args()

    output_root = "/mnt/rynnbot_shanghai/haoyu/Embodied-Data/depth/RDT-1B"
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

        keyword = "RDT-1B/"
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
            image_files = VideoHandler.process(video_abs_path, local_work_dir, fps=process_fps)

            MAX_FRAMES_PER_CHUNK = 200
            chunked_npz_paths = []

            num_frames = len(image_files)
            for i in range(0, num_frames, MAX_FRAMES_PER_CHUNK):
                chunk_files = image_files[i : i + MAX_FRAMES_PER_CHUNK]
                chunk_id = i // MAX_FRAMES_PER_CHUNK
                chunk_export_dir = os.path.join(local_work_dir, f"chunk_{chunk_id}")
                
                print(f"  -> 处理分段 {chunk_id}: {len(chunk_files)} 帧")
                
                # 运行推理（分段读取图像）
                service.run_local_inference(
                    image_paths=chunk_files,
                    export_dir=chunk_export_dir,
                    export_format=export_format,
                    process_res=process_res,
                    process_res_method="lower_bound_resize",
                    export_feat_layers=export_feat_layers,
                    use_ray_pose=False,
                    conf_thresh_percentile=40,
                    num_max_points=200_000,
                    show_cameras=False
                )
                
                # 记录生成的 npz 路径
                chunk_npz = os.path.join(chunk_export_dir, "exports/mini_npz/results.npz")
                if wait_for_file_stable(chunk_npz):
                    chunked_npz_paths.append(chunk_npz)
                    print(f"  [成功] 分段 {chunk_id} 已就绪")
                else:
                    print(f"  [错误] 分段 {chunk_id} 写入超时或损坏，跳过此分段")
                # 强制释放显存
                torch.cuda.empty_cache()

            # 4. 合并所有分段的 NPZ 结果
            final_local_export_path = os.path.join(local_work_dir, "exports/mini_npz")
            os.makedirs(final_local_export_path, exist_ok=True)
            final_npz_file = os.path.join(final_local_export_path, "results.npz")
            
            print(f"  -> 正在合并 {len(chunked_npz_paths)} 个分段结果...")
            merge_npz_files(chunked_npz_paths, final_npz_file)
            # 4. 运行推理（从本地硬盘读取图片，写入结果到本地硬盘）
            # service.run_local_inference(
            #     image_paths=image_files,
            #     export_dir=local_work_dir,
            #     export_format=export_format,
            #     process_res=process_res,
            #     process_res_method="lower_bound_resize", # README 推荐提速项
            #     export_feat_layers=export_feat_layers,
            #     use_ray_pose=False, # 提速核心， README 建议关闭
            #     conf_thresh_percentile=40,
            #     num_max_points=200_000,
            #     show_cameras=False
            # )
            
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
            torch.cuda.empty_cache()  # 清理显存缓存
            gc.collect()              # 清理内存垃圾