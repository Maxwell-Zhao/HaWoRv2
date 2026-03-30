import argparse
import sys
import os
print(f"--- DEBUG INFO: GLCONTEXT_BACKEND is set to: {os.environ.get('GLCONTEXT_BACKEND')} ---")
import torch
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import joblib
from scripts.scripts_test_video.detect_track_video import detect_world_data
from scripts.scripts_test_video.hawor_video import load_hawor, world_infiller, world_motion_estimation
from scripts.scripts_test_video.hawor_slam import hawor_slam
from hawor.utils.process import get_mano_faces, run_mano, run_mano_left
from lib.eval_utils.custom_utils import load_slam_cam
from lib.vis.run_vis2 import run_vis2_on_video, run_vis2_on_video_cam,run_vis_points_on_video
import trimesh
from infiller.lib.model.network import TransformerModel
from pathlib import Path


def get_mano_keypoint_indices():
    keypoint_indices = {
        # 指尖 (5个点)
        'TIPS': [745, 333, 444, 555, 672],
        # 远端指间关节 (DIP) - 指尖前的第一个关节 (4个点)
        'DIP': [321, 432, 543, 661], 
        # 中端指间关节 (PIP) - 中间关节 (5个点)
        'PIP': [729, 317, 428, 539, 657],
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

def load_model():
    checkpoint = './weights/hawor/checkpoints/hawor.ckpt'
    infiller_weight = './weights/hawor/checkpoints/infiller.pt'

    model, model_cfg = load_hawor(checkpoint)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = model.to(device)
    model.eval()
    weight_path = infiller_weight
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    ckpt = torch.load(weight_path, map_location=device)
    pos_dim = 3
    shape_dim = 10
    num_joints = 15
    rot_dim = (num_joints + 1) * 6 # rot6d
    repr_dim = 2 * (pos_dim + shape_dim + rot_dim)
    nhead = 8 # repr_dim = 154
    horizon = 120
    filling_model = TransformerModel(seq_len=horizon, input_dim=repr_dim, d_model=384, nhead=nhead, d_hid=2048, nlayers=8, dropout=0.05, out_dim=repr_dim, masked_attention_stage=True)
    filling_model.to(device)
    filling_model.load_state_dict(ckpt['transformer_encoder_state_dict'])
    filling_model.eval()

    return model, model_cfg, filling_model

def hand_mocap(world_type, world_task):
    epic_path = '/mnt/rynnbot_hangzhou/haoyu/megasam_output_new/EPIC_KITCHENS_back_10part/'
    egodex_path = '/mnt/Ulanqab/haoyu/segmentation_output/EgoDex/'

    image_path = epic_path + f'{world_type}/{world_task}/'
    slam_path = epic_path + f'{world_type}/{world_task}/'
    # image_path = f'/mnt/Ulanqab/haoyu/segmentation_output/EgoDex/{world_type}/{world_task}/'
    # slam_path = f'/mnt/Ulanqab/haoyu/megasam_output/EgoDex/{world_type}/{world_task}/'
    # save_file = f'/mnt/Ulanqab/haoyu/pointworld-data/EgoDexMocap/{world_type}/{world_task}/'
    save_file = f'/mnt/damovl/haoyu/pointworld-data/EgoDexMocap/{world_type}/{world_task}/'
    
    image_file = []
    for item_name in os.listdir(image_path):
        item_path = os.path.join(image_path, item_name)
        if os.path.isdir(item_path):
            image_file.append(item_path)

    slam_file = []
    # for item_name in os.listdir(slam_path):
    #     item_path = os.path.join(slam_path, item_name)
    #     if os.path.isdir(item_path):
    #         slam_file.append(item_path)
    for item_name in os.listdir(slam_path):
        # 判断文件名是否以指定的字符串结尾
        if item_name.endswith("_hawor_format.npz"):
            item_path = os.path.join(slam_path, item_name)
            if os.path.isfile(item_path):
                slam_file.append(item_path)
    
    if len(image_file) != len(slam_file):
        print('-'*40)
        print('image_file',len(image_file))
        print('slam_file',len(slam_file))
        print('image_file and slam_file do not match')
        import pdb; pdb.set_trace()
    else:
        print('-'*40)
        print('image_file',len(image_file))
        print('slam_file',len(slam_file))

    model, model_cfg, filling_model = load_model()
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


    from tqdm import tqdm

    for current_image_path in tqdm(image_file, desc=f"{{world_type}}/{world_task}"):
        current_image_path = 'P28_04_4_cut potato'
        current_image_path = Path(current_image_path)
        current_image_path = current_image_path.name
        print('current_image_path',current_image_path)
        slam_file = slam_path + '/' + current_image_path + '_hawor_format.npz'
        img_folder = os.path.join(image_path, current_image_path, "gsam2_frames")
        seq_folder = os.path.join(save_file, current_image_path)
        save_path = save_file + '/' + current_image_path + '.npz'
        
        
        # ['tstamp', 'disps', 'traj', 'img_focal', 'img_center', 'scale']
        data = np.load(slam_file)

        img_focal = data['img_focal']
        start_idx, end_idx, seq_folder, imgfiles = detect_world_data(seq_folder, img_folder)
        frame_chunks_all, img_focal = world_motion_estimation(start_idx, end_idx, seq_folder, model, model_cfg, img_folder,img_focal)

        R_w2c_sla_all, t_w2c_sla_all, R_c2w_sla_all, t_c2w_sla_all = load_slam_cam(slam_file)
        pred_trans, pred_rot, pred_hand_pose, pred_betas, pred_valid = world_infiller(filling_model, img_folder,seq_folder,start_idx, end_idx, frame_chunks_all,slam_file)

        
        # vis sequence for this video
        hand2idx = {"right": 1,"left": 0}
        vis_start = 0
        vis_end = pred_trans.shape[1] - 1
                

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
        keypoint_indices = get_mano_keypoint_indices()

        right_sample_indices = keypoint_indices
        left_sample_indices = keypoint_indices

        right_point_cloud_sequence = right_dict['vertices'][:, :, right_sample_indices, :]
        left_point_cloud_sequence = left_dict['vertices'][:, :, left_sample_indices, :]

        left_pc_dict = {'points': left_point_cloud_sequence}
        right_pc_dict = {'points': right_point_cloud_sequence}

        # ======================================================================

        left_verts_cam_seq = left_dict['vertices'].squeeze(0)  # Shape: (num_frames, 778, 3)
        right_verts_cam_seq = right_dict['vertices'].squeeze(0) # Shape: (num_frames, 778, 3)

        num_frames = left_verts_cam_seq.shape[0]
        left_verts_world_seq = torch.zeros_like(left_verts_cam_seq)
        right_verts_world_seq = torch.zeros_like(right_verts_cam_seq)

        R_c2w_sla_all = R_c2w_sla_all.cuda()
        t_c2w_sla_all = t_c2w_sla_all.cuda()
        for i in range(num_frames):
            # 获取当前帧的 c2w 变换
            R_c2w = R_c2w_sla_all[i]  # Shape: (3, 3)
            t_c2w = t_c2w_sla_all[i]  # Shape: (3)

            # 获取当前帧的相机坐标系下的手部顶点
            left_verts_cam = left_verts_cam_seq[i]   # Shape: (778, 3)
            right_verts_cam = right_verts_cam_seq[i] # Shape: (778, 3)
            
            left_verts_world_seq[i] = torch.einsum('ij,nj->ni', R_c2w, left_verts_cam) + t_c2w
            right_verts_world_seq[i] = torch.einsum('ij,nj->ni', R_c2w, right_verts_cam) + t_c2w


        left_verts_world_np = left_verts_world_seq.cpu().numpy()
        right_verts_world_np = right_verts_world_seq.cpu().numpy()

        # 获取面部信息 (确保 faces_left 和 faces_right 是 numpy array)
        left_faces_np = np.array(faces_left)
        right_faces_np = np.array(faces_right)

        np.savez(
            save_path,
            left_verts=left_verts_world_np,
            right_verts=right_verts_world_np,
            left_faces=left_faces_np,
            right_faces=right_faces_np
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", type=str, default='extra')
    parser.add_argument("--task", type=str, default='basic_pick_place')
    args = parser.parse_args()
    hand_mocap(args.type, args.task)


