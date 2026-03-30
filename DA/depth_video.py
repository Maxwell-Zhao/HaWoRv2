import os
import torch
from da3_streaming.api import DA3Streaming

video_path = "/mnt/rynnbot_shanghai/haoyu/Depth-Anything-3/normal_video.mp4"
output_dir = "/mnt/rynnbot_shanghai/haoyu/Depth-Anything-3/output_video"
os.makedirs(output_dir, exist_ok=True)

model_id = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"正在从 {model_id} 加载模型...")
model = DA3Streaming.from_pretrained(model_id).to(device)

print("开始视频推理...")
model.inference_video(
    video_path=video_path,
    output_dir=output_dir,
    fps=15,             # 建议降采样到 15fps 提高处理速度，如果要全量处理设为 None
    process_res=480,    # 处理分辨率，设为 480 或 720
    export_format="mp4" # 导出格式：mp4 (可视化) 或 ply/glb (3D)
)

print(f"处理完成！结果保存在: {output_dir}")
