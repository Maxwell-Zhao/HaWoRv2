import os
from depth_anything_3.services.inference_service import run_inference
from depth_anything_3.services.input_handlers import VideoHandler, InputHandler, parse_export_feat
from depth_anything_3.utils.constants import DEFAULT_MODEL, DEFAULT_EXPORT_DIR
import torch
import time

input_video = "/mnt/rynnbot_shanghai/haoyu/Depth-Anything-3/normal_video.mp4"
model_dir = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
export_dir = "/mnt/rynnbot_shanghai/haoyu/Depth-Anything-3/demo1"
fps = 15.0
export_format = "mini_npz-glb"
device = "cuda"

final_export_dir = InputHandler.handle_export_dir(export_dir, auto_cleanup=True)

print(f"正在从视频提取帧，FPS={fps}...")
image_files = VideoHandler.process(input_video, final_export_dir, fps=100.0)

export_feat_layers = parse_export_feat("")

print("开始执行推理...")
start_time = time.perf_counter()

run_inference(
    image_paths=image_files,
    export_dir=final_export_dir,
    model_dir=model_dir,
    device=device,
    backend_url=None,
    export_format=export_format,
    process_res=504,
    process_res_method="upper_bound_resize",
    export_feat_layers=export_feat_layers,
    use_ray_pose=False,
    ref_view_strategy="saddle_balanced",
    conf_thresh_percentile=40.0,
    num_max_points=1_000_000,
    show_cameras=True,
    feat_vis_fps=15,
)

