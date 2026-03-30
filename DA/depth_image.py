import glob, os, torch
from depth_anything_3.api import DepthAnything3

device = torch.device("cuda")
# 加载最强模型（嵌套系列，带物理尺度）
model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE-1.1")
model = model.to(device=device)

# 设置图片路径
example_path = "your_images_folder/" # 或者是单张图片列表
images = sorted(glob.glob(os.path.join(example_path, "*.png")))

# 开始推理
prediction = model.inference(images)