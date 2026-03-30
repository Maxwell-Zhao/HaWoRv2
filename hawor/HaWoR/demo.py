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
from lib.eval_utils.custom_utils import load_slam_cam
from lib.vis.run_vis2 import run_vis2_on_video, run_vis2_on_video_cam,run_vis_points_on_video
import trimesh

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
    print(f"Selected {len(unique_indices)} unique anatomical keypoint vertices.")
    return unique_indices


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_focal", type=float)
    parser.add_argument("--video_path", type=str, default='/mnt/Ulanqab/haoyu/HaWoR/example/10.webm')
    parser.add_argument("--input_type", type=str, default='file')
    parser.add_argument("--checkpoint",  type=str, default='./weights/hawor/checkpoints/hawor.ckpt')
    parser.add_argument("--infiller_weight",  type=str, default='./weights/hawor/checkpoints/infiller.pt')
    parser.add_argument("--vis_mode",  type=str, default='world', help='cam | world')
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
    # R_w2c_sla_all, t_w2c_sla_all, R_c2w_sla_all, t_c2w_sla_all = load_slam_cam(slam_path)
    R_w2c_sla_all, t_w2c_sla_all, R_c2w_sla_all, t_c2w_sla_all, extracted_focal = load_depth_anything_cam(slam_path)

    # 将之前不连续的手部mocap拼接起来，成为一个完整的手部序列
    pred_trans, pred_rot, pred_hand_pose, pred_betas, pred_valid = hawor_infiller(args, start_idx, end_idx, frame_chunks_all,slam_path)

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
    right_dict = {
            'vertices': right_verts.unsqueeze(0),
            'faces': faces_right,
        }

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

    keypoint_indices = get_mano_keypoint_indices()

    right_sample_indices = keypoint_indices
    left_sample_indices = keypoint_indices

    right_point_cloud_sequence = right_dict['vertices'][:, :, right_sample_indices, :]
    left_point_cloud_sequence = left_dict['vertices'][:, :, left_sample_indices, :]

    left_pc_dict = {'points': left_point_cloud_sequence}
    right_pc_dict = {'points': right_point_cloud_sequence}

    # ======================================================================

    # left_verts_cam_seq = left_dict['vertices'].squeeze(0)  # Shape: (num_frames, 778, 3)
    # right_verts_cam_seq = right_dict['vertices'].squeeze(0) # Shape: (num_frames, 778, 3)
    # print('left_verts_cam_seq',left_verts_cam_seq.shape)
    # print('right_verts_cam_seq',right_verts_cam_seq.shape)

    # num_frames = left_verts_cam_seq.shape[0]
    # left_verts_world_seq = torch.zeros_like(left_verts_cam_seq)
    # right_verts_world_seq = torch.zeros_like(right_verts_cam_seq)

    # for i in range(num_frames):
    #     # 获取当前帧的 c2w 变换
    #     R_c2w = R_c2w_sla_all[i]  # Shape: (3, 3)
    #     t_c2w = t_c2w_sla_all[i]  # Shape: (3)

    #     # 获取当前帧的相机坐标系下的手部顶点
    #     left_verts_cam = left_verts_cam_seq[i]   # Shape: (778, 3)
    #     right_verts_cam = right_verts_cam_seq[i] # Shape: (778, 3)
        
    #     # 执行变换: P_world = R_c2w @ P_cam + t_c2w
    #     left_verts_world_seq[i] = torch.einsum('ij,nj->ni', R_c2w, left_verts_cam) + t_c2w
    #     right_verts_world_seq[i] = torch.einsum('ij,nj->ni', R_c2w, right_verts_cam) + t_c2w

    # ply_output_dir = os.path.join(seq_folder, "ply_sequence_world")
    # os.makedirs(ply_output_dir, exist_ok=True)
    # print(f"Saving PLY sequence to: {ply_output_dir}")

    # left_verts_world_np = left_verts_world_seq.numpy()
    # right_verts_world_np = right_verts_world_seq.numpy()

    # right_verts_world_np = right_verts_world_np * 2.5

    # # 获取面部信息 (确保 faces_left 和 faces_right 是 numpy array)
    # left_faces_np = np.array(faces_left)
    # right_faces_np = np.array(faces_right)

    # for i in range(num_frames):
    #     # --- 保存左手 ---
    #     # 创建Trimesh对象
    #     left_mesh = trimesh.Trimesh(vertices=left_verts_world_np[i], faces=left_faces_np)
    #     # 定义输出路径
    #     left_ply_path = os.path.join(ply_output_dir, f"left_hand_{i:05d}.ply")
    #     # 导出文件
    #     left_mesh.export(left_ply_path)

    #     # --- 保存右手 ---
    #     # 创建Trimesh对象
    #     right_mesh = trimesh.Trimesh(vertices=right_verts_world_np[i], faces=right_faces_np)
    #     # 定义输出路径
    #     right_ply_path = os.path.join(ply_output_dir, f"right_hand_{i:05d}.ply")
    #     # 导出文件
    #     right_mesh.export(right_ply_path)

    #     # 打印进度
    #     if (i + 1) % 100 == 0 or (i + 1) == num_frames:
    #         print(f"  Saved frame {i + 1}/{num_frames}")

    # print("-" * 30)
    # print("PLY sequence saved successfully.")

    # import pdb; pdb.set_trace()

    # ======================================================================
    keypoint_indices = get_mano_keypoint_indices()

    # right_sample_indices = keypoint_indices
    # left_sample_indices = keypoint_indices

    # right_point_cloud_sequence = right_dict['vertices'][:, :, right_sample_indices, :]
    # left_point_cloud_sequence = left_dict['vertices'][:, :, left_sample_indices, :]

    # R_x = torch.tensor([[1,  0,  0],
    #                     [0, -1,  0],
    #                     [0,  0, -1]]).float()

    # R_c2w_sla_all = torch.einsum('ij,njk->nik', R_x, R_c2w_sla_all)
    # t_c2w_sla_all = torch.einsum('ij,nj->ni', R_x, t_c2w_sla_all)
    # R_w2c_sla_all = R_c2w_sla_all.transpose(-1, -2)
    # t_w2c_sla_all = -torch.einsum("bij,bj->bi", R_w2c_sla_all, t_c2w_sla_all)

    # left_dict['vertices'] = torch.einsum('ij,btnj->btni', R_x, left_dict['vertices'].cpu())
    # right_dict['vertices'] = torch.einsum('ij,btnj->btni', R_x, right_dict['vertices'].cpu())

    # left_point_cloud_sequence = torch.einsum('ij,btnj->btni', R_x, left_point_cloud_sequence.cpu())
    # right_point_cloud_sequence = torch.einsum('ij,btnj->btni', R_x, right_point_cloud_sequence.cpu())

    # left_pc_dict = {'points': left_point_cloud_sequence}
    # right_pc_dict = {'points': right_point_cloud_sequence}
    # ======================================================================

    # R_x = torch.tensor([[1,  0,  0],
    #                     [0, -1,  0],
    #                     [0,  0, -1]]).float()
    # R_c2w_sla_all = torch.einsum('ij,njk->nik', R_x, R_c2w_sla_all)
    # t_c2w_sla_all = torch.einsum('ij,nj->ni', R_x, t_c2w_sla_all)
    # R_w2c_sla_all = R_c2w_sla_all.transpose(-1, -2)
    # t_w2c_sla_all = -torch.einsum("bij,bj->bi", R_w2c_sla_all, t_c2w_sla_all)
    # left_dict['vertices'] = torch.einsum('ij,btnj->btni', R_x, left_dict['vertices'].cpu())
    # right_dict['vertices'] = torch.einsum('ij,btnj->btni', R_x, right_dict['vertices'].cpu())
    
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

    elif args.vis_mode == 'points':
        output_pth = os.path.join(seq_folder, f"vis_points_{vis_start}_{vis_end}")
        print('save in',output_pth)
        if not os.path.exists(output_pth):
            os.makedirs(output_pth)
        image_names = imgfiles[vis_start:vis_end]
        print(f"Visualizing POINTS from frame {vis_start} to {vis_end}")
        run_vis_points_on_video(
            left_pc_dict, 
            right_pc_dict, 
            output_pth, 
            img_focal, 
            image_names, 
            R_c2w=R_c2w_sla_all[vis_start:vis_end], 
            t_c2w=t_c2w_sla_all[vis_start:vis_end], 
        )

    print("finish")



