import argparse
import sys
import os
print(f"--- DEBUG INFO: GLCONTEXT_BACKEND is set to: {os.environ.get('GLCONTEXT_BACKEND')} ---")
import torch
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import joblib
from scripts.scripts_test_video.detect_track_video import detect_track_video
from scripts.scripts_test_video.hawor_video import hawor_motion_estimation, hawor_infiller
# from scripts.scripts_test_video.hawor_slam import hawor_slam
from hawor.utils.process import get_mano_faces, run_mano, run_mano_left
# from lib.eval_utils.custom_utils import load_slam_cam
from lib.vis.run_vis2 import run_vis2_on_video, run_vis2_on_video_cam,run_vis_points_on_video
import trimesh
import pickle
from scipy.spatial.transform import Rotation as R

def load_depth_anything_cam(fpath):
    data = np.load(fpath, allow_pickle=True)
    # 假设 extrinsics 形状是 (N, 3, 4)
    ext = torch.tensor(data['extrinsics']).float() 
    # 假设 intrinsics 形状是 (N, 3, 3)
    K = torch.tensor(data['intrinsics']).float()

    # 1. 提取 R_w2c 和 t_w2c
    R_w2c_sla = ext[:, :3, :3]
    t_w2c_sla = ext[:, :3, 3]

    # 2. 计算 C2W (Camera-to-World)
    # R_c2w = R_w2c^T
    # t_c2w = -R_w2c^T @ t_w2c
    R_c2w_sla = R_w2c_sla.transpose(-1, -2)
    t_c2w_sla = -torch.einsum("bij,bj->bi", R_c2w_sla, t_w2c_sla)

    # 3. 提取焦距 (通常取 fx 和 fy 的平均值，或者直接用 fx)
    # K 结构: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    focal_length = K[0, 0, 0].item() 

    return R_w2c_sla, t_w2c_sla, R_c2w_sla, t_c2w_sla, focal_length

def get_mano_keypoint_indices():
    keypoint_indices = {
        # 指尖 (5个点)
        'TIPS': [745, 333, 444, 555, 672],
        # 远端指间关节 (DIP) - 指尖前的第一个关节 (4个点)
        'DIP': [321, 432, 543, 661], 
        # 中端指间关节 (PIP) - 中间关节 (5个点)
        'PIP': [729, 317, 428, 539, 657],"""  """
        # 掌指关节 (MCP) - 手掌和手指连接处 (5个点)
        'MCP': [13, 299, 410, 521, 639],
        # 手指根部/指蹼处 (4个点)
        'WEB': [298, 409, 520, 638],
        # 手腕 (8个点)
        'WRIST': [1, 3, 4, 10, 16, 22, 113, 114],
        # 拇指根部肌肉 (4个点)
        'THUMB_BASE': [11, 21, 20, 18],
        # 手掌中心和边缘 (19个点)
        'PALM': [0, 14, 116, 117, 118, 122, 234, 239, 279, 215, 300,
                 411, 522, 640, 92, 38, 257, 477, 695],
        # 在手指和手背上额外采的点，以增加覆盖范围 (68个点)
        'EXTRA_COVERAGE': [
             68,  82,  83, 287, 288, 497, 498, 715, 716, # 指背
             59,  60,  56,  52,                          # 拇指
            283, 284, 245, 246,                          # 食指
            493, 494, 453, 454,                          # 中指
            711, 712, 691, 692,                          # 小指
            260, 480, 700,                               # 手掌侧面
             78, 108, 121, 120,                          # 拇指根
            356, 357, 334, 335,                          # 食指指节
            467, 468, 445, 446,                          # 中指指节
            578, 579, 556, 557,                          # 无名指指节
            696, 697, 673, 674,                          # 小指指节
             96, 214, 278, 323, 350, 371, 392,           # 手背轮廓
            434, 461, 482, 503, 545, 572, 593, 614, 
            652, 688, 725, 749, 758, 762,
        ]
    }
    all_indices = []
    for key, indices in keypoint_indices.items():
        all_indices.extend(indices)
    unique_indices = np.unique(np.array(all_indices))
    print(f"Selected {len(unique_indices)} unique anatomical keypoint vertices.")
    return unique_indices


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_focal", type=float)
    parser.add_argument("--video_path", type=str, default='/mnt/Ulanqab/haoyu/HaWoR/example/10.webm')
    parser.add_argument("--input_type", type=str, default='file')
    parser.add_argument("--checkpoint",  type=str, default='./weights/hawor/checkpoints/hawor.ckpt')
    parser.add_argument("--infiller_weight",  type=str, default='./weights/hawor/checkpoints/infiller.pt')
    parser.add_argument("--vis_mode",  type=str, default='cam', help='cam | world')
    args = parser.parse_args()

    # 利用yolo进行detect，最后的结果会保存在npy里
    # np.save(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_boxes.npy', boxes_)
    # np.save(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_tracks.npy', tracks_)
    start_idx, end_idx, seq_folder, imgfiles = detect_track_video(args)

    # frame_chunks_all: 一个字典，记录了左手和右手各自在视频中出现的连续片段的帧号
    # img_focal (float): 使用的相机焦距。
    # cam_space/0/*.json 和 cam_space/1/*.json: 一系列 JSON 文件，分块保存了左手和右手在相机坐标系下的 MANO 参数
    # model_masks.npy: 一个布尔类型的 NumPy 数组，尺寸为 (总帧数, 高, 宽)。它就是每一帧的手部mask，用于后续的 SLAM 模块。
    frame_chunks_all, img_focal = hawor_motion_estimation(args, start_idx, end_idx, seq_folder)

    # slam_path = os.path.join(seq_folder, f"SLAM/hawor_slam_w_scale_{start_idx}_{end_idx}.npz")
    # if not os.path.exists(slam_path):
    #     # 把这个替换成mega-slam
    #     hawor_slam(args, start_idx, end_idx)
    # slam_path = os.path.join(seq_folder, f"SLAM/hawor_slam_w_scale_{start_idx}_{end_idx}.npz")
    slam_path = '/mnt/Ulanqab/haoyu/HaWoR/example/results.npz'
    R_w2c_sla_all, t_w2c_sla_all, R_c2w_sla_all, t_c2w_sla_all, extracted_focal = load_depth_anything_cam(slam_path)
    # R_w2c_sla_all, t_w2c_sla_all, R_c2w_sla_all, t_c2w_sla_all = load_slam_cam(slam_path)

    # 将之前不连续的手部mocap拼接起来，成为一个完整的手部序列
    pred_trans, pred_rot, pred_hand_pose, pred_betas, pred_valid = hawor_infiller(args, start_idx, end_idx, frame_chunks_all, slam_path)

    # vis sequence for this video
    hand2idx = {
        "right": 1,
        "left": 0
    }
    vis_start = 0
    vis_end = pred_trans.shape[1] - 1
            
    # get faces
    faces = get_mano_faces()
    faces_new = np.array([[92, 38, 234],
            [234, 38, 239],
            [38, 122, 239],
            [239, 122, 279],
            [122, 118, 279],
            [279, 118, 215],
            [118, 117, 215],
            [215, 117, 214],
            [117, 119, 214],
            [214, 119, 121],
            [119, 120, 121],
            [121, 120, 78],
            [120, 108, 78],
            [78, 108, 79]])
    faces_right = np.concatenate([faces, faces_new], axis=0)

    # get right hand vertices
    hand = 'right'
    hand_idx = hand2idx[hand]
    pred_glob_r = run_mano(pred_trans[hand_idx:hand_idx+1, vis_start:vis_end], pred_rot[hand_idx:hand_idx+1, vis_start:vis_end], pred_hand_pose[hand_idx:hand_idx+1, vis_start:vis_end], betas=pred_betas[hand_idx:hand_idx+1, vis_start:vis_end])
    right_verts = pred_glob_r['vertices'][0]
    right_dict = {'vertices': right_verts.unsqueeze(0),'faces': faces_right,}

    # get left hand vertices
    faces_left = faces_right[:,[0,2,1]]
    hand = 'left'

    hand_idx = hand2idx[hand]
    pred_glob_l = run_mano_left(pred_trans[hand_idx:hand_idx+1, vis_start:vis_end], pred_rot[hand_idx:hand_idx+1, vis_start:vis_end], pred_hand_pose[hand_idx:hand_idx+1, vis_start:vis_end], betas=pred_betas[hand_idx:hand_idx+1, vis_start:vis_end])
    left_verts = pred_glob_l['vertices'][0]
    left_dict = {'vertices': left_verts.unsqueeze(0),'faces': faces_left,}
    # ======================================================================
    # ======================================================================
    R_x = torch.tensor([[1,  0,  0],
                        [0, -1,  0],
                        [0,  0, -1]]).float()
    R_c2w_sla_all = torch.einsum('ij,njk->nik', R_x, R_c2w_sla_all)
    t_c2w_sla_all = torch.einsum('ij,nj->ni', R_x, t_c2w_sla_all)
    R_w2c_sla_all = R_c2w_sla_all.transpose(-1, -2)
    t_w2c_sla_all = -torch.einsum("bij,bj->bi", R_w2c_sla_all, t_c2w_sla_all)
    left_dict['vertices'] = torch.einsum('ij,btnj->btni', R_x, left_dict['vertices'].cpu())
    right_dict['vertices'] = torch.einsum('ij,btnj->btni', R_x, right_dict['vertices'].cpu())


    # ======================================================================
    # EgoScale 数据保存逻辑
    # ======================================================================

    # 1. 获取 MANO 标准 21 个关节 (Joints)
    # run_mano 输出的 'joints' 形状是 (B, T, 21, 3)
    # 这里的坐标是在当前帧的 Camera 坐标系下的
    right_joints_cam = pred_glob_r['joints'][0].cpu()  # [T, 21, 3]
    left_joints_cam = pred_glob_l['joints'][0].cpu()    # [T, 21, 3]

    # 获取手部在相机系下的全局旋转 (Root Orientation)
    # pred_rot 形状 [2, T, 3] (轴角格式)
    right_root_rot_cam_aa = pred_rot[hand2idx['right']].cpu()
    left_root_rot_cam_aa = pred_rot[hand2idx['left']].cpu()

    T_frames = right_joints_cam.shape[0]

    # 2. 定义“世界坐标系”：以第一帧相机 (t=0) 为基准
    # T_c2w_0: 第一帧相机到 SLAM 世界的变换
    T_c2w_0 = torch.eye(4)
    T_c2w_0[:3, :3] = R_c2w_sla_all[0].cpu()
    T_c2w_0[:3, 3] = t_c2w_sla_all[0].cpu()

    # T_w2c0: SLAM 世界到第一帧相机的变换（用于把所有帧转到第一帧坐标系）
    T_w2c0 = torch.inverse(T_c2w_0)

    egoscale_data = []

    for t in range(T_frames):
        # --- A. 获取当前帧相机在 SLAM 世界中的位姿 ---
        T_c2w_t = torch.eye(4)
        T_c2w_t[:3, :3] = R_c2w_sla_all[t].cpu()
        T_c2w_t[:3, 3] = t_c2w_sla_all[t].cpu()

        # --- B. 计算当前帧相机相对于第一帧相机的位姿 (Camera Global Trajectory) ---
        # T_c0_to_ct = T_w2c0 * T_c2w_t
        T_relative_cam = T_w2c0 @ T_c2w_t

        # --- C. 坐标转换函数 ---
        def transform_to_fixed_world(joints_cam):
            # 1. Cam_t -> SLAM_World: T_c2w_t * P_cam
            # 2. SLAM_World -> Cam_0: T_w2c0 * P_world
            # 结果即为在“以第一帧为原点”的系下的坐标
            ones = torch.ones((joints_cam.shape[0], 1))
            joints_homo = torch.cat([joints_cam, ones], dim=1) # [21, 4]
            joints_fixed_world = (T_relative_cam @ joints_homo.T).T
            return joints_fixed_world[:, :3]

        # 计算世界系下的关节坐标
        right_joints_fixed_world = transform_to_fixed_world(right_joints_cam[t])
        left_joints_fixed_world = transform_to_fixed_world(left_joints_cam[t])

        # --- D. 计算旋转矩阵 ---
        # 相机系下的旋转矩阵
        r_rot_cam_mat = R.from_rotvec(right_root_rot_cam_aa[t].numpy()).as_matrix()
        l_rot_cam_mat = R.from_rotvec(left_root_rot_cam_aa[t].numpy()).as_matrix()

        # 第一帧世界系下的旋转矩阵 = 相机相对旋转 * 手部相机旋转
        r_rot_fixed_world_mat = T_relative_cam[:3, :3].numpy() @ r_rot_cam_mat
        l_rot_fixed_world_mat = T_relative_cam[:3, :3].numpy() @ l_rot_cam_mat

        # --- E. 封装每一帧的数据 ---
        frame_entry = {
            'frame_idx': t,
            'valid': pred_valid[:, t], # 左右手在该帧是否有效
            
            # 相机内参
            'intrinsics': {
                'focal_length': img_focal,
                'extracted_focal': extracted_focal
            },

            # 相机相对于第一帧的位姿 (用于去除头动)
            'camera_pose_in_fixed_world': T_relative_cam.numpy(),

            'right': {
                # 1. 相机系数据 (Local) -> 用于 Retargeting 到灵巧手关节
                'joints_3d_cam': right_joints_cam[t].numpy(),
                'root_rot_cam_mat': r_rot_cam_mat,
                
                # 2. 固定世界系数据 (Global) -> 用于计算手臂 Delta W (腕部运动)
                'joints_3d_fixed_world': right_joints_fixed_world.numpy(),
                'root_rot_fixed_world_mat': r_rot_fixed_world_mat,
                
                # 腕部 6D 位姿 (通常取 Joint 0)
                'wrist_pose_fixed_world': {
                    'pos': right_joints_fixed_world[0].numpy(),
                    'quat_xyzw': R.from_matrix(r_rot_fixed_world_mat).as_quat()
                }
            },

            'left': {
                'joints_3d_cam': left_joints_cam[t].numpy(),
                'root_rot_cam_mat': l_rot_cam_mat,
                'joints_3d_fixed_world': left_joints_fixed_world.numpy(),
                'root_rot_fixed_world_mat': l_rot_fixed_world_mat,
                'wrist_pose_fixed_world': {
                    'pos': left_joints_fixed_world[0].numpy(),
                    'quat_xyzw': R.from_matrix(l_rot_fixed_world_mat).as_quat()
                }
            },

            'mano_params': {
                'hand_pose': pred_hand_pose[:, t].numpy(),
                'betas': pred_betas[:, t].numpy(),
                'transl': pred_trans[:, t].numpy()
            }
        }
        egoscale_data.append(frame_entry)

    # 3. 保存文件
    video_name = os.path.basename(args.video_path).split('.')[0]
    save_path = os.path.join(seq_folder, f"{video_name}_egoscale_dataset.pkl")

    with open(save_path, 'wb') as f:
        pickle.dump({
            'metadata': {
                'video_path': args.video_path,
                'coord_system': 'fixed_world_origin_at_frame_0',
                'joint_format': 'MANO_21_joints'
            },
            'frames': egoscale_data
        }, f)

    print(f"\n[SUCCESS] EgoScale Human Data saved to: {save_path}")


    if args.vis_mode == 'world': 
        output_pth = os.path.join(seq_folder, f"vis_{vis_start}_{vis_end}")
        print('save in',output_pth)
        if not os.path.exists(output_pth):
            os.makedirs(output_pth)
        image_names = imgfiles[vis_start:vis_end]
        print(f"vis {vis_start} to {vis_end}")
        run_vis2_on_video(left_dict, right_dict, output_pth, img_focal, image_names, R_c2w=R_c2w_sla_all[vis_start:vis_end], t_c2w=t_c2w_sla_all[vis_start:vis_end])
    elif args.vis_mode == 'cam':
        output_pth = os.path.join(seq_folder, f"vis_{vis_start}_{vis_end}")
        if not os.path.exists(output_pth):
            os.makedirs(output_pth)
        image_names = imgfiles[vis_start:vis_end]
        print(f"vis {vis_start} to {vis_end}")
        run_vis2_on_video_cam(left_dict, right_dict, output_pth, img_focal, image_names, R_w2c=R_w2c_sla_all[vis_start:vis_end], t_w2c=t_w2c_sla_all[vis_start:vis_end])
        # run_vis_with_pyrender(left_dict, right_dict, output_pth, img_focal, image_names, R_w2c=R_w2c_sla_all[vis_start:vis_end], t_w2c=t_w2c_sla_all[vis_start:vis_end])




