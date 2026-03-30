import os
import sys
import inspect
import collections
import numpy as np
import pickle
from scipy.spatial.transform import Rotation as R
import torch
from scripts.scripts_test_video.detect_track_video import detect_track_video, detect_track_video_hawor
from scripts.scripts_test_video.hawor_video import hawor_motion_estimation, hawor_infiller,load_hawor, hawor_motion_estimation_hawor,hawor_infiller_hawor
import argparse
# os.environ["TORCH_LOAD_WEIGHTS_ONLY"] = "False"
# print(f"--- DEBUG INFO: GLCONTEXT_BACKEND is set to: {os.environ.get('GLCONTEXT_BACKEND')} ---")
from hawor.utils.process import get_mano_faces, run_mano, run_mano_left
from lib.eval_utils.custom_utils import load_slam_cam
from lib.vis.run_vis2 import run_vis2_on_video, run_vis2_on_video_cam,run_vis_points_on_video
import json

def load_depth_anything_cam(fpath):
    data = np.load(fpath, allow_pickle=True)
    ext = torch.tensor(data['extrinsics']).float() 
    K = torch.tensor(data['intrinsics']).float()

    R_w2c_sla = ext[:, :3, :3]
    t_w2c_sla = ext[:, :3, 3]

    R_c2w_sla = R_w2c_sla.transpose(-1, -2)
    t_c2w_sla = -torch.einsum("bij,bj->bi", R_c2w_sla, t_w2c_sla)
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
    return unique_indices

def hawor(video_path, slam_path, model, img_focal, infiller_weight, vis_mode, save):
    start_idx, end_idx, seq_folder, imgfiles = detect_track_video_hawor(video_path, save)
    video_name = os.path.basename(video_path).split('.')[0]
    save_path = os.path.join(seq_folder, f"{video_name}_egoscale_dataset.pkl")

    if os.path.exists(save_path):
        print(f">>> [SKIP] {video_name} 已经处理过，跳过。文件位于: {save_path}")
        return True, None
    
    try:
        R_w2c_sla_all, t_w2c_sla_all, R_c2w_sla_all, t_c2w_sla_all, extracted_focal = load_depth_anything_cam(slam_path)
    except Exception as e:
        print(f">>> [ERROR] 无法加载 SLAM 文件: {slam_path}, Error: {e}")
        return False, video_path
    
    slam_max_frames = R_c2w_sla_all.shape[0]

    if end_idx != slam_max_frames:
        print(f">>> [INCONSISTENT] 视频检测到 {end_idx} 帧，但 SLAM 只有 {slam_max_frames} 帧。跳过。")
        return False, video_path


    frame_chunks_all, img_focal = hawor_motion_estimation_hawor(model, video_path, start_idx, end_idx, seq_folder, img_focal)
    
    img_focal = extracted_focal if extracted_focal is not None else img_focal
    pred_trans, pred_rot, pred_hand_pose, pred_betas, pred_valid = hawor_infiller_hawor(video_path, infiller_weight, start_idx, end_idx, frame_chunks_all, slam_path, seq_folder)

    num_frames = pred_trans.shape[1]
    action_data = {
        'right': {'wrist_world_4x4': [], 'joints_pose': []},
        'left':  {'wrist_world_4x4': [], 'joints_pose': []},
        'valid_mask': pred_valid
    }
    
    hand2idx = {
        "right": 1,
        "left": 0
    }
    vis_start = 0
    vis_end = pred_trans.shape[1] 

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
    left_dict = {
            'vertices': left_verts.unsqueeze(0),
            'faces': faces_left,
        }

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
    right_joints_cam_raw = pred_glob_r['joints'][0].cpu()  # [T, 21, 3]
    left_joints_cam_raw = pred_glob_l['joints'][0].cpu()    # [T, 21, 3]

    right_joints_cam = torch.einsum('ij,tnj->tni', R_x, right_joints_cam_raw)
    left_joints_cam = torch.einsum('ij,tnj->tni', R_x, left_joints_cam_raw)

    right_root_rot_cam_aa = pred_rot[hand2idx['right']] 
    left_root_rot_cam_aa = pred_rot[hand2idx['left']]

    T_frames = right_joints_cam.shape[0]

    T_c2w_0 = torch.eye(4)
    T_c2w_0[:3, :3] = R_c2w_sla_all[0].cpu()
    T_c2w_0[:3, 3] = t_c2w_sla_all[0].cpu()

    T_w2c0 = torch.inverse(T_c2w_0)

    egoscale_data = []

    # 确保 R_x 是 numpy 格式以便后续矩阵运算
    R_x_np = R_x.numpy() 

    # 确定安全的最大帧数，防止 SLAM 或 Mocap 帧数不一致
    safe_T = min(T_frames, R_c2w_sla_all.shape[0])
    egoscale_data = []

    for t in range(safe_T):
        # --- A. 获取当前帧相机位姿 ---
        T_c2w_t = torch.eye(4)
        T_c2w_t[:3, :3] = R_c2w_sla_all[t].cpu()
        T_c2w_t[:3, 3] = t_c2w_sla_all[t].cpu()
        T_relative_cam = T_w2c0 @ T_c2w_t

        def transform_to_fixed_world(joints_cam_frame):
            ones = torch.ones((joints_cam_frame.shape[0], 1))
            joints_homo = torch.cat([joints_cam_frame, ones], dim=1) 
            joints_fixed_world = (T_relative_cam @ joints_homo.T).T
            return joints_fixed_world[:, :3]

        # 计算世界系下的关节坐标
        right_joints_fixed_world = transform_to_fixed_world(right_joints_cam[t])
        left_joints_fixed_world = transform_to_fixed_world(left_joints_cam[t])

        # --- D. 计算旋转矩阵 (增加 R_x 对齐) ---
        # 注意：这里去掉了 .numpy() 因为从 hawor_infiller 出来的通常已经是 ndarray
        r_rot_mano_mat = R.from_rotvec(right_root_rot_cam_aa[t]).as_matrix()
        l_rot_mano_mat = R.from_rotvec(left_root_rot_cam_aa[t]).as_matrix()

        # 【关键修正】旋转矩阵也需要左乘 R_x 变换
        r_rot_cam_mat = R_x_np @ r_rot_mano_mat
        l_rot_cam_mat = R_x_np @ l_rot_mano_mat

        # 第一帧世界系下的旋转矩阵
        r_rot_fixed_world_mat = T_relative_cam[:3, :3].numpy() @ r_rot_cam_mat
        l_rot_fixed_world_mat = T_relative_cam[:3, :3].numpy() @ l_rot_cam_mat

        # --- E. 封装数据 ---
        frame_entry = {
            'frame_idx': t,
            'valid': pred_valid[:, t], # numpy array 不需要 .numpy()
            
            'intrinsics': {
                'focal_length': float(img_focal),
                'extracted_focal': float(extracted_focal) if extracted_focal else None
            },

            'camera_pose_in_fixed_world': T_relative_cam.numpy(),

            'right': {
                'joints_3d_cam': right_joints_cam[t].numpy(), # 这是 Tensor，需要 .numpy()
                'root_rot_cam_mat': r_rot_cam_mat,
                
                'joints_3d_fixed_world': right_joints_fixed_world.numpy(),
                'root_rot_fixed_world_mat': r_rot_fixed_world_mat,
                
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
                # pred_hand_pose 等已经是 numpy，不需要额外转换
                'hand_pose': pred_hand_pose[:, t],
                'betas': pred_betas[:, t],
                'transl': pred_trans[:, t]
            }
        }
        egoscale_data.append(frame_entry)


    with open(save_path, 'wb') as f:
        pickle.dump({
            'metadata': {
                'video_path': video_path,
                'coord_system': 'fixed_world_origin_at_frame_0',
                'joint_format': 'MANO_21_joints'
            },
            'frames': egoscale_data
        }, f)

    print(f"\n[SUCCESS] EgoScale Human Data saved to: {save_path}")
    return True, None

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_focal", type=float)
    parser.add_argument("--meta", type=str, default='/mnt/Ulanqab/haoyu/HaWoR/ssv_paired.json')
    parser.add_argument("--save", type=str, default='/mnt/rynnbot_shanghai/haoyu/Embodied-Data/mocap/ssv/')
    parser.add_argument("--checkpoint",  type=str, default='./weights/hawor/checkpoints/hawor.ckpt')
    parser.add_argument("--infiller_weight",  type=str, default='./weights/hawor/checkpoints/infiller.pt')
    parser.add_argument("--vis_mode",  type=str, default='cam', help='cam | world')
    parser.add_argument("--slice", type=int, default=30)
    parser.add_argument("--id", type=int, default=0)
    args = parser.parse_args()

    model, model_cfg = load_hawor(args.checkpoint)
    with open(args.meta, 'r', encoding='utf-8') as f:
        all_data = json.load(f)

    total = len(all_data)
    shard_size = int(np.ceil(total / args.slice))
    current_shard = all_data[args.id * shard_size : (args.id + 1) * shard_size]

    print(f"Shard {args.id}: 待处理视频数 {len(current_shard)}")
    inconsistent_videos = []
    shard_total = len(current_shard)
    for count, item in enumerate(current_shard, 1):
        video_path = item['video']
        slam_path = item['depth']
        success, bad_path = hawor(video_path, slam_path, model, args.img_focal, args.infiller_weight, args.vis_mode, args.save)
        if not success:
            inconsistent_videos.append(bad_path)

    if inconsistent_videos:
        error_log_path = os.path.join(args.save, f"ssv_{args.slice}_{args.id}.json")
        with open(error_log_path, 'w', encoding='utf-8') as f:
            json.dump(inconsistent_videos, f, indent=4, ensure_ascii=False)
        print(f"\n[FINISH] 共发现 {len(inconsistent_videos)} 个长度不匹配视频，已保存至: {error_log_path}")
    else:
        print("\n[FINISH] 本批次所有视频长度匹配。")

            


