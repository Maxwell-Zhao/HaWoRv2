import pandas as pd
import numpy as np

df = pd.read_parquet('/mnt/Ulanqab/haoyu/HaWoR/episode_000001/timeseries.parquet')

# 查看第一个样本的关节数量
num_joints = len(df['observation.state.joint'].iloc[0])
print(f"关节数量: {num_joints}")

# 将列表转换为 NumPy 矩阵方便计算 (Shape: [3106, num_joints])
states = np.stack(df['observation.state.joint'].values)
actions = np.stack(df['action.joint'].values)

print("状态矩阵形状:", states.shape)
print("动作矩阵形状:", actions.shape)

import cv2

video_path = '/mnt/Ulanqab/haoyu/HaWoR/episode_000001/observation.images.head.mp4'
cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)

print(f"视频总帧数: {total_frames}")
print(f"视频 FPS: {fps}")
cap.release()

