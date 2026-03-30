import numpy as np

# 加载导出的 npz 文件
data = np.load('/mnt/rynnbot_shanghai/haoyu/Depth-Anything-3/output_da3/exports/mini_npz/results.npz')

# depth, conf, extrinsics, intrinsics

# 1. 获取相机内参 (Intrinsics)
# 形状通常是 [N, 3, 3]，代表每一帧的相机内参
intrinsics = data['intrinsics']
print('intrinsics',intrinsics.shape)
depth = data['depth']
print('depth',depth.shape)

