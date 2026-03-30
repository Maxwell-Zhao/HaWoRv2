import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

def reconstruct_and_save_ply(slam_path, output_ply_path):
    """
    从 SLAM 输出的 npz 文件中加载第一帧数据，重建点云并保存为 PLY 文件。

    参数:
    - slam_path (str): 输入的 .npz 文件路径。
    - output_ply_path (str): 输出的 .ply 文件路径。
    """
    # --- 1. 加载数据 ---
    try:
        data = np.load(slam_path)
        print(f"成功加载文件: {slam_path}")
    except FileNotFoundError:
        print(f"错误: 文件未找到 at {slam_path}")
        return

    # 提取第一帧的数据和相机参数
    disparity_map = data['disps'][0]   # 第一帧的视差图
    pose = data['traj'][0]             # 第一帧的相机位姿 [tx, ty, tz, qx, qy, qz, qw]
    
    fx = fy = data['img_focal']        # 焦距 (假设 fx=fy)
    cx, cy = data['img_center']        # 主点
    scale = data['scale']              # 全局尺度因子

    H, W = disparity_map.shape
    print(f"图像尺寸 (HxW): {H}x{W}")
    print(f"相机内参: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    print(f"全局尺度因子: {scale:.4f}")

    # --- 2. 视差转深度 ---
    # 过滤掉无效的或非常小的视差值，以避免深度值过大或除零错误
    valid_mask = disparity_map > 1e-3
    depth_map = np.zeros_like(disparity_map)
    # 深度 = 1 / 视差。同时应用全局尺度因子
    depth_map[valid_mask] = (1.0 / disparity_map[valid_mask]) * scale

    # --- 3. 反投影 (从 2D像素+深度 -> 3D相机坐标) ---
    # 创建像素坐标网格
    u = np.arange(W)
    v = np.arange(H)
    u, v = np.meshgrid(u, v)

    # 反投影公式
    x_cam = (u - cx) * depth_map / fx
    y_cam = (v - cy) * depth_map / fy
    z_cam = depth_map

    # 将 x, y, z 堆叠成 (H, W, 3) 的数组，然后展平为 (N, 3)
    # 只选择有效的点
    points_cam = np.stack((x_cam, y_cam, z_cam), axis=-1)[valid_mask]
    print(f"从第一帧中重建了 {len(points_cam)} 个有效的三维点。")

    # --- 4. 坐标系变换 (从相机坐标 -> 世界坐标) ---
    # 提取位姿的平移和旋转部分
    translation = pose[:3]
    quaternion = pose[3:] # qx, qy, qz, qw

    # 使用 scipy 处理四元数旋转
    # 注意：scipy 的 from_quat 期望 [x, y, z, w] 格式，与文件中的顺序一致
    rot = Rotation.from_quat(quaternion)

    # 将点从相机坐标系旋转并平移到世界坐标系
    # 注意：SLAM位姿通常定义了从“相机到世界”的变换
    points_world = rot.apply(points_cam) + translation
    
    # --- 5. 保存为 PLY 文件 ---
    # 创建 open3d 点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_world)

    # 保存点云文件
    o3d.io.write_point_cloud(output_ply_path, pcd)
    print(f"点云已成功保存到: {output_ply_path}")
    print("你可以使用 CloudCompare 或 MeshLab 等软件打开查看。")

# ==================== 主程序 ====================
if __name__ == '__main__':
    # 输入文件路径 (请替换为你的路径)
    slam_results_path = '/mnt/damovl/haoyu/megasam/mega-sam/outputs_cvd/23_action_1_hawor_format.npz'
    
    # 定义输出文件路径
    output_point_cloud_path = 'point_cloud_frame_0.ply'
    
    # 执行重建和保存
    reconstruct_and_save_ply(slam_results_path, output_point_cloud_path)

