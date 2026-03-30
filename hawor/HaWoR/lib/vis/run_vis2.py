import os
import cv2
import numpy as np
import torch
import trimesh

import lib.vis.viewer as viewer_utils
from lib.vis.wham_tools.tools import checkerboard_geometry
# 在你的 run_vis2.py 文件顶部添加这些导入
import os
import cv2
import numpy as np
# import pyrender
import trimesh

def camera_marker_geometry(radius, height):
    vertices = np.array(
        [
            [-radius, -radius, 0],
            [radius, -radius, 0],
            [radius, radius, 0],
            [-radius, radius, 0],
            [0, 0, - height],
        ]
    )

    faces = np.array(
        [[0, 1, 2], [0, 2, 3], [1, 0, 4], [2, 1, 4], [3, 2, 4], [0, 3, 4],]
    )

    face_colors = np.array(
        [
            [0.5, 0.5, 0.5, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
        ]
    )
    return vertices, faces, face_colors

def create_sphere_geometry(radius=0.01, color=[1.0, 0.0, 0.0, 1.0]):
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    
    vertices = np.array(sphere.vertices)
    faces = np.array(sphere.faces)

    face_colors = np.tile(np.array(color), (len(faces), 1))
    
    return vertices, faces, face_colors

def run_vis2_on_video(res_dict, res_dict2, output_pth, focal_length, image_names, R_c2w=None, t_c2w=None, interactive=False):
    img0 = cv2.imread(image_names[0])
    height, width, _ = img0.shape

    world_mano = {}
    world_mano['vertices'] = res_dict['vertices']
    world_mano['faces'] = res_dict['faces']

    world_mano2 = {}
    world_mano2['vertices'] = res_dict2['vertices']
    world_mano2['faces'] = res_dict2['faces']

    vis_dict = {}
    color_idx = 0
    world_mano['vertices'] = world_mano['vertices']
    for _id, _verts in enumerate(world_mano['vertices']):
        verts = _verts.cpu().numpy() # T, N, 3
        body_faces = world_mano['faces']
        body_meshes = {
            "v3d": verts,
            "f3d": body_faces,
            "vc": None,
            "name": f"hand_{_id}",
            # "color": "pace-green",
            "color": "director-purple",
        }
        vis_dict[f"hand_{_id}"] = body_meshes
        color_idx += 1
    
    world_mano2['vertices'] = world_mano2['vertices']
    for _id, _verts in enumerate(world_mano2['vertices']):
        verts = _verts.cpu().numpy() # T, N, 3
        body_faces = world_mano2['faces']
        body_meshes = {
            "v3d": verts,
            "f3d": body_faces,
            "vc": None,
            "name": f"hand2_{_id}",
            # "color": "pace-blue",
            "color": "director-blue",
        }
        vis_dict[f"hand2_{_id}"] = body_meshes
        color_idx += 1
    
    v, f, vc, fc = checkerboard_geometry(length=100, c1=0, c2=0, up="z")
    v[:, 2] -= 2 # z plane
    gound_meshes = {
        "v3d": v,
        "f3d": f,
        "vc": vc,
        "name": "ground",
        "fc": fc,
        "color": -1,
    }
    vis_dict["ground"] = gound_meshes

    num_frames = len(world_mano['vertices'][_id])
    Rt = np.zeros((num_frames, 3, 4))
    Rt[:, :3, :3] = R_c2w[:num_frames]
    Rt[:, :3, 3] = t_c2w[:num_frames]

    verts, faces, face_colors = camera_marker_geometry(0.05, 0.1)
    verts = np.einsum("tij,nj->tni", Rt[:, :3, :3], verts) + Rt[:, None, :3, 3]
    camera_meshes = {
        "v3d": verts,
        "f3d": faces,
        "vc": None,
        "name": "camera",
        "fc": face_colors,
        "color": -1,
    }
    vis_dict["camera"] = camera_meshes

    side_source = torch.tensor([0.463, -0.478, 2.456])
    side_target = torch.tensor([0.026, -0.481, -3.184])
    up = torch.tensor([1.0, 0.0, 0.0])
    view_camera = lookat_matrix(side_source, side_target, up)

    # =================================================================
    # =================================================================
    # if view_camera.shape == (3, 3):
    #     R = view_camera.numpy() if torch.is_tensor(view_camera) else view_camera
    #     t = -R @ side_source.numpy() # 计算平移向量
    #     view_camera_4x4 = np.eye(4)
    #     view_camera_4x4[:3, :3] = R
    #     view_camera_4x4[:3, 3] = t
    # else:
    #     # 如果已经是 4x4，直接转换成 numpy
    #     view_camera_4x4 = view_camera.numpy() if torch.is_tensor(view_camera) else view_camera

    # viewer_Rt = np.tile(view_camera_4x4, (num_frames, 1, 1)) 

    # =================================================================
    # =================================================================
    viewer_Rt = np.tile(view_camera[:3, :4], (num_frames, 1, 1))

    meshes = viewer_utils.construct_viewer_meshes(
        vis_dict, draw_edges=False, flat_shading=False
    )

    vis_h, vis_w = (height, width)
    K = np.array(
        [
            [1000, 0, vis_w / 2],
            [0, 1000, vis_h / 2],
            [0, 0, 1]
        ]
    )
    
    print('viewer_Rt',viewer_Rt.shape)
    print('K',K.shape)
    print('vis_w',vis_w)
    print('vis_h',vis_h)
    data = viewer_utils.ViewerData(viewer_Rt, K, vis_w, vis_h)
    batch = (meshes, data)

    if interactive:
        viewer = viewer_utils.ARCTICViewer(interactive=False, size=(vis_w, vis_h))
        print('save in',os.path.join(output_pth, 'aitviewer'))
        viewer.render_seq(batch, out_folder=os.path.join(output_pth, 'aitviewer'))
    else:
        viewer = viewer_utils.ARCTICViewer(interactive=False, size=(vis_w, vis_h), render_types=['video'])
        if os.path.exists(os.path.join(output_pth, 'aitviewer', "video_0.mp4")):
            os.remove(os.path.join(output_pth, 'aitviewer', "video_0.mp4"))
        print("save in ",os.path.join(output_pth, 'aitviewer', "video_0.mp4"))
        viewer.render_seq(batch, out_folder=os.path.join(output_pth, 'aitviewer'))
        return os.path.join(output_pth, 'aitviewer', "video_0.mp4")



# ======================================================================
# ======================================================================
from tqdm import tqdm 
import cv2
import os

import cv2
import numpy as np
import torch
import os
from aitviewer.renderables.spheres import Spheres

def run_vis_points_on_video(left_pc_dict, right_pc_dict, output_pth, img_focal, image_names, R_c2w, t_c2w):
    output_dir = os.path.join(output_pth, 'point_cloud_vis')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    num_frames = R_c2w.shape[0]
    img0 = cv2.imread(image_names[0])
    height, width, _ = img0.shape
    
    # left_pc_dict['points'] torch.Size([1, 120, 117, 3])
    left_pcs = left_pc_dict['points'].squeeze(0).cpu().numpy()
    right_pcs = right_pc_dict['points'].squeeze(0).cpu().numpy()
    # left_points_cam = left_pc_dict['points'].cpu()   # (1, T, N, 3)
    # right_points_cam = right_pc_dict['points'].cpu() # (1, T, N, 3)

    # left_points_world = torch.einsum('tij, btnj -> btni', R_c2w, left_points_cam) + t_c2w.unsqueeze(0).unsqueeze(2)
    # right_points_world = torch.einsum('tij, btnj -> btni', R_c2w, right_points_cam) + t_c2w.unsqueeze(0).unsqueeze(2)
    
    # left_pcs = left_points_world.squeeze(0).numpy() # (T, N, 3)
    # right_pcs = right_points_world.squeeze(0).numpy() # (T, N, 3)

    # ===========两个手的点===========    
    left_hand_pc = Spheres(
        positions=left_pcs,            # 注意：aitviewer源码中参数名叫 centers
        color=(1.0, 0.0, 0.0, 1.0),  # 红色
        radius=0.005,                # 球体半径，即点的大小 (5mm)
        name="left_hand_pc"
    )

    right_hand_pc = Spheres(
        positions=right_pcs,
        color=(0.0, 0.0, 1.0, 1.0),  # 蓝色
        radius=0.005,
        name="right_hand_pc"
    )

    # ===========地面的mesh===========
    standard_meshes_dict = {}
    v, f, vc, fc = checkerboard_geometry(length=100, c1=0, c2=0, up="z")
    v[:, 2] -= 2.0
    standard_meshes_dict["ground"] = {
        "v3d": v, "f3d": f, "vc": vc, "name": "ground", "fc": fc, "color": -1,
    }

    # ===========摄像机的mesh===========
    Rt_cam = np.zeros((num_frames, 3, 4))
    Rt_cam[:, :3, :3] = R_c2w.cpu().numpy()
    Rt_cam[:, :3, 3] = t_c2w.cpu().numpy()
    verts, faces, face_colors = camera_marker_geometry(0.05, 0.1)
    verts = np.einsum("tij,nj->tni", Rt_cam[:, :3, :3], verts) + Rt_cam[:, None, :3, 3]
    standard_meshes_dict["camera"] = {
        "v3d": verts, "f3d": faces, "vc": None, "name": "camera", "fc": face_colors, "color": -1,
    }
    
    meshes = viewer_utils.construct_viewer_meshes(standard_meshes_dict, draw_edges=False, flat_shading=True)

    all_renderables = {}
    all_renderables['left_hand_pc'] = left_hand_pc
    all_renderables['right_hand_pc'] = right_hand_pc
    all_renderables.update(meshes)
    # all_renderables = [left_hand_pc, right_hand_pc] + meshes_list

    # ===========设置虚拟相机===========
    side_source = torch.tensor([0.463, -0.478, 2.456])
    side_target = torch.tensor([0.026, -0.481, -3.184])
    up = torch.tensor([1.0, 0.0, 0.0])
    view_camera = lookat_matrix(side_source, side_target, up)
    viewer_Rt = np.tile(view_camera[:3, :4], (num_frames, 1, 1))
    K = np.array(
        [[1000, 0, width / 2],
         [0, 1000, height / 2],
         [0, 0, 1]]
    )
    
    # ===========render videos===========
    data = viewer_utils.ViewerData(
        Rt=viewer_Rt, 
        K=K, 
        cols=width, 
        rows=height, 
    )

    batch = (all_renderables, data)

    output_video_path = os.path.join(output_dir, "video_0.mp4")
    if os.path.exists(output_video_path):
        os.remove(output_video_path)

    viewer = viewer_utils.ARCTICViewer(
        interactive=False, 
        size=(width, height), 
        render_types=['video']
    )

    viewer.v.width = width
    viewer.v.height = height
    viewer.render_seq(batch, out_folder=output_dir)

    return output_video_path

# def run_vis_points_on_video(left_pc_dict, right_pc_dict, output_pth, focal_length, image_names, R_c2w=None, t_c2w=None, interactive=False):
#     img0 = cv2.imread(image_names[0])
#     height, width, _ = img0.shape

#     world_mano = {}
#     world_mano['vertices'] = res_dict['vertices']
#     world_mano['faces'] = res_dict['faces']

#     world_mano2 = {}
#     world_mano2['vertices'] = res_dict2['vertices']
#     world_mano2['faces'] = res_dict2['faces']

#     vis_dict = {}
#     color_idx = 0
#     world_mano['vertices'] = world_mano['vertices']
#     for _id, _verts in enumerate(world_mano['vertices']):
#         verts = _verts.cpu().numpy() # T, N, 3
#         body_faces = world_mano['faces']
#         body_meshes = {
#             "v3d": verts,
#             "f3d": body_faces,
#             "vc": None,
#             "name": f"hand_{_id}",
#             # "color": "pace-green",
#             "color": "director-purple",
#         }
#         vis_dict[f"hand_{_id}"] = body_meshes
#         color_idx += 1
    
#     world_mano2['vertices'] = world_mano2['vertices']
#     for _id, _verts in enumerate(world_mano2['vertices']):
#         verts = _verts.cpu().numpy() # T, N, 3
#         body_faces = world_mano2['faces']
#         body_meshes = {
#             "v3d": verts,
#             "f3d": body_faces,
#             "vc": None,
#             "name": f"hand2_{_id}",
#             # "color": "pace-blue",
#             "color": "director-blue",
#         }
#         vis_dict[f"hand2_{_id}"] = body_meshes
#         color_idx += 1
    
#     v, f, vc, fc = checkerboard_geometry(length=100, c1=0, c2=0, up="z")
#     v[:, 2] -= 2 # z plane
#     gound_meshes = {
#         "v3d": v,
#         "f3d": f,
#         "vc": vc,
#         "name": "ground",
#         "fc": fc,
#         "color": -1,
#     }
#     vis_dict["ground"] = gound_meshes

#     num_frames = len(world_mano['vertices'][_id])
#     Rt = np.zeros((num_frames, 3, 4))
#     Rt[:, :3, :3] = R_c2w[:num_frames]
#     Rt[:, :3, 3] = t_c2w[:num_frames]

#     verts, faces, face_colors = camera_marker_geometry(0.05, 0.1)
#     verts = np.einsum("tij,nj->tni", Rt[:, :3, :3], verts) + Rt[:, None, :3, 3]
#     camera_meshes = {
#         "v3d": verts,
#         "f3d": faces,
#         "vc": None,
#         "name": "camera",
#         "fc": face_colors,
#         "color": -1,
#     }
#     vis_dict["camera"] = camera_meshes

#     side_source = torch.tensor([0.463, -0.478, 2.456])
#     side_target = torch.tensor([0.026, -0.481, -3.184])
#     up = torch.tensor([1.0, 0.0, 0.0])
#     view_camera = lookat_matrix(side_source, side_target, up)
#     viewer_Rt = np.tile(view_camera[:3, :4], (num_frames, 1, 1))

#     meshes = viewer_utils.construct_viewer_meshes(
#         vis_dict, draw_edges=False, flat_shading=False
#     )

#     vis_h, vis_w = (height, width)
#     K = np.array(
#         [
#             [1000, 0, vis_w / 2],
#             [0, 1000, vis_h / 2],
#             [0, 0, 1]
#         ]
#     )
    
#     data = viewer_utils.ViewerData(viewer_Rt, K, vis_w, vis_h)
#     batch = (meshes, data)

#     if interactive:
#         viewer = viewer_utils.ARCTICViewer(interactive=False, size=(vis_w, vis_h))
#         print('save in',os.path.join(output_pth, 'aitviewer'))
#         viewer.render_seq(batch, out_folder=os.path.join(output_pth, 'aitviewer'))
#     else:
#         viewer = viewer_utils.ARCTICViewer(interactive=False, size=(vis_w, vis_h), render_types=['video'])
#         if os.path.exists(os.path.join(output_pth, 'aitviewer', "video_0.mp4")):
#             os.remove(os.path.join(output_pth, 'aitviewer', "video_0.mp4"))
#         print("save in ",os.path.join(output_pth, 'aitviewer', "video_0.mp4"))
#         viewer.render_seq(batch, out_folder=os.path.join(output_pth, 'aitviewer'))
#         return os.path.join(output_pth, 'aitviewer', "video_0.mp4")

    

def run_vis2_on_video_cam(res_dict, res_dict2, output_pth, focal_length, image_names, R_w2c=None, t_w2c=None):
    
    img0 = cv2.imread(image_names[0])
    height, width, _ = img0.shape

    world_mano = {}
    world_mano['vertices'] = res_dict['vertices']
    world_mano['faces'] = res_dict['faces']

    world_mano2 = {}
    world_mano2['vertices'] = res_dict2['vertices']
    world_mano2['faces'] = res_dict2['faces']

    vis_dict = {}
    color_idx = 0
    world_mano['vertices'] = world_mano['vertices']
    for _id, _verts in enumerate(world_mano['vertices']):
        verts = _verts.cpu().numpy() # T, N, 3
        body_faces = world_mano['faces']
        body_meshes = {
            "v3d": verts,
            "f3d": body_faces,
            "vc": None,
            "name": f"hand_{_id}",
            # "color": "pace-green",
            "color": "director-purple",
        }
        vis_dict[f"hand_{_id}"] = body_meshes
        color_idx += 1
    
    world_mano2['vertices'] = world_mano2['vertices']
    for _id, _verts in enumerate(world_mano2['vertices']):
        verts = _verts.cpu().numpy() # T, N, 3
        body_faces = world_mano2['faces']
        body_meshes = {
            "v3d": verts,
            "f3d": body_faces,
            "vc": None,
            "name": f"hand2_{_id}",
            # "color": "pace-blue",
            "color": "director-blue",
        }
        vis_dict[f"hand2_{_id}"] = body_meshes
        color_idx += 1

    meshes = viewer_utils.construct_viewer_meshes(
        vis_dict, draw_edges=False, flat_shading=False
    )

    num_frames = len(world_mano['vertices'][_id])
    Rt = np.zeros((num_frames, 3, 4))
    Rt[:, :3, :3] = R_w2c[:num_frames]
    Rt[:, :3, 3] = t_w2c[:num_frames]

    cols, rows = (width, height)
    K = np.array(
        [
            [focal_length, 0, width / 2],
            [0, focal_length, height / 2],
            [0, 0, 1]
        ]
    )
    vis_h = height
    vis_w = width

    data = viewer_utils.ViewerData(Rt, K, cols, rows, imgnames=image_names)
    batch = (meshes, data)

    viewer = viewer_utils.ARCTICViewer(interactive=False, size=(vis_w, vis_h))
    viewer.render_seq(batch, out_folder=os.path.join(output_pth, 'aitviewer'))

def lookat_matrix(source_pos, target_pos, up):
    """
    IMPORTANT: USES RIGHT UP BACK XYZ CONVENTION
    :param source_pos (*, 3)
    :param target_pos (*, 3)
    :param up (3,)
    """
    *dims, _ = source_pos.shape
    up = up.reshape(*(1,) * len(dims), 3)
    up = up / torch.linalg.norm(up, dim=-1, keepdim=True)
    back = normalize(target_pos - source_pos)
    right = normalize(torch.linalg.cross(up, back))
    up = normalize(torch.linalg.cross(back, right))
    R = torch.stack([right, up, back], dim=-1)
    return make_4x4_pose(R, source_pos)

def make_4x4_pose(R, t):
    """
    :param R (*, 3, 3)
    :param t (*, 3)
    return (*, 4, 4)
    """
    dims = R.shape[:-2]
    pose_3x4 = torch.cat([R, t.view(*dims, 3, 1)], dim=-1)
    bottom = (
        torch.tensor([0, 0, 0, 1], device=R.device)
        .reshape(*(1,) * len(dims), 1, 4)
        .expand(*dims, 1, 4)
    )
    return torch.cat([pose_3x4, bottom], dim=-2)

def normalize(x):
    return x / torch.linalg.norm(x, dim=-1, keepdim=True)

def save_mesh_to_obj(vertices, faces, file_path):
    # 创建一个 Trimesh 对象
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    
    # 导出为 .obj 文件
    mesh.export(file_path)
    print(f"Mesh saved to {file_path}")

