import sys
import os
sys.path.insert(0, os.path.dirname(__file__) + '/../..')

import argparse
import numpy as np
from glob import glob
from lib.pipeline.tools import detect_track
from natsort import natsorted
import subprocess
import cv2
from natsort import natsorted
from glob import glob
from collections import defaultdict

def visualize_tracks(img_folder, track_file, output_folder):
    print(f"创建输出目录: {output_folder}")
    os.makedirs(output_folder, exist_ok=True)

    print("加载图片文件和轨迹数据...")
    img_files = natsorted(glob(os.path.join(img_folder, '*.jpg')))
    if not img_files:
        print(f"错误: 在 '{img_folder}' 中未找到图片。请先运行 detect_track_video。")
        return
        
    try:
        # model_tracks.npy 是一个字典 {track_id: [detection_info, ...]}
        tracks = np.load(track_file, allow_pickle=True).item()
    except FileNotFoundError:
        print(f"错误: 未找到轨迹文件 '{track_file}'。请先运行 detect_track_video。")
        return

    frame_to_detections = defaultdict(list)
    for track_id, detections in tracks.items():
        for det in detections:
            # 在 hawor_motion_estimation 中，bbox 的键是 'det_box'
            # 我们假设这里的结构也是类似的
            if 'det_box' in det:
                frame_idx = det['frame']
                bbox = det['det_box'][0] # det_box 可能是 [[x1,y1,x2,y2]] 的形式
                frame_to_detections[frame_idx].append({'track_id': track_id, 'bbox': bbox})

    # 4. 生成一组鲜艳的颜色用于区分不同的轨迹
    # 使用 track_id 来选择颜色
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (0, 255, 255), (255, 0, 255),
        (128, 0, 0), (0, 128, 0), (0, 0, 128),
        (128, 128, 0), (0, 128, 128), (128, 0, 128)
    ]

    # 5. 遍历每一帧，绘制并保存
    print("开始处理并绘制每一帧...")
    total_frames = len(img_files)
    for frame_idx, img_path in enumerate(img_files):
        if (frame_idx + 1) % 50 == 0:
            print(f"  处理中: 帧 {frame_idx + 1} / {total_frames}")

        img = cv2.imread(img_path)

        # 检查当前帧是否有检测结果
        if frame_idx in frame_to_detections:
            detections_on_frame = frame_to_detections[frame_idx]
            
            for det in detections_on_frame:
                track_id = det['track_id']
                bbox = det['bbox']
                
                # 获取bbox坐标并转换为整数
                x1, y1, x2, y2 = map(int, bbox[:4])
                
                # 根据 track_id 选择颜色
                color = colors[int(track_id) % len(colors)]
                
                # 绘制边界框
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2) # 2是线条粗细
                
                # 准备要绘制的文本
                label = f"ID: {track_id}"
                
                # 计算文本放置的位置（在框的左上角）
                text_pos = (x1, y1 - 10)
                
                # 绘制文本背景
                (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(img, (x1, y1 - text_height - 15), (x1 + text_width, y1 - 10), color, -1)
                
                # 绘制文本
                cv2.putText(img, label, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # 保存带标注的图片
        output_path = os.path.join(output_folder, os.path.basename(img_path))
        cv2.imwrite(output_path, img)
        
    print(f"可视化完成！结果保存在: {output_folder}")

# def extract_frames(video_path, output_folder):
#     if not os.path.exists(output_folder):
#         os.makedirs(output_folder)

#     command = [
#         'ffmpeg',               
#         '-i', video_path,       
#         '-vf', 'fps=30',         
#         '-start_number', '0',
#         os.path.join(output_folder, '%04d.jpg')  
#     ]

#     subprocess.run(command, check=True)
def extract_frames(video_path, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    command = [
        'ffmpeg',               
        '-i', video_path,       
        '-q:v', '2',              # 新增：保证提取出的图片质量（2是高质量，范围1-31）
        '-start_number', '0',
        os.path.join(output_folder, '%04d.jpg')  
    ]

    # 解释：删掉了 '-vf', 'fps=30'
    # 这样 ffmpeg 会按照视频原始的 12fps 提取，总共只会生成约 44 张图片
    subprocess.run(command, check=True)


def detect_world_data(seq_folder, img_folder):
    os.makedirs(seq_folder, exist_ok=True)
    os.makedirs(img_folder, exist_ok=True)
    imgfiles = natsorted(glob(f'{img_folder}/*.jpg'))

    start_idx = 0
    end_idx = len(imgfiles)
    # if os.path.exists(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_boxes.npy'):
    #     print(f"skip track for {start_idx}_{end_idx}")
    #     return start_idx, end_idx, seq_folder, imgfiles
    os.makedirs(f"{seq_folder}/tracks_{start_idx}_{end_idx}", exist_ok=True)
    boxes_, tracks_ = detect_track(imgfiles, thresh=0.2)
    np.save(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_boxes.npy', boxes_)
    np.save(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_tracks.npy', tracks_)

    return start_idx, end_idx, seq_folder, imgfiles

def detect_track_video(args):
    file = args.video_path
    root = os.path.dirname(file)
    seq = os.path.basename(file).split('.')[0]

    seq_folder = f'{root}/{seq}'
    img_folder = f'{seq_folder}/extracted_images'
    os.makedirs(seq_folder, exist_ok=True)
    os.makedirs(img_folder, exist_ok=True)
    print(f'Running detect_track on {file} ...')

    ##### Extract Frames #####
    imgfiles = natsorted(glob(f'{img_folder}/*.jpg'))
    # print(imgfiles[:10])
    if len(imgfiles) > 0:
        print("Skip extracting frames")
    else:
        _ = extract_frames(file, img_folder)
    imgfiles = natsorted(glob(f'{img_folder}/*.jpg'))

    ##### Detection + Track #####
    print('Detect and Track ...')

    start_idx = 0
    end_idx = len(imgfiles)

    if os.path.exists(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_boxes.npy'):
        print(f"skip track for {start_idx}_{end_idx}")
        return start_idx, end_idx, seq_folder, imgfiles
    os.makedirs(f"{seq_folder}/tracks_{start_idx}_{end_idx}", exist_ok=True)
    boxes_, tracks_ = detect_track(imgfiles, thresh=0.2)
    np.save(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_boxes.npy', boxes_)
    np.save(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_tracks.npy', tracks_)

    return start_idx, end_idx, seq_folder, imgfiles

def detect_track_video_hawor(video_path, save):
    file = video_path
    root = os.path.dirname(file)
    seq = os.path.basename(file).split('.')[0]

    seq_folder = f'{save}/{seq}'
    img_folder = f'{seq_folder}/extracted_images'
    os.makedirs(seq_folder, exist_ok=True)
    os.makedirs(img_folder, exist_ok=True)
    print(f'Running detect_track on {file} ...')

    ##### Extract Frames #####
    imgfiles = natsorted(glob(f'{img_folder}/*.jpg'))
    # print(imgfiles[:10])
    if len(imgfiles) > 0:
        print("Skip extracting frames")
    else:
        _ = extract_frames(file, img_folder)
    imgfiles = natsorted(glob(f'{img_folder}/*.jpg'))

    ##### Detection + Track #####
    print('Detect and Track ...')

    start_idx = 0
    end_idx = len(imgfiles)

    if os.path.exists(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_boxes.npy'):
        print(f"skip track for {start_idx}_{end_idx}")
        return start_idx, end_idx, seq_folder, imgfiles
    os.makedirs(f"{seq_folder}/tracks_{start_idx}_{end_idx}", exist_ok=True)
    boxes_, tracks_ = detect_track(imgfiles, thresh=0.2)
    np.save(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_boxes.npy', boxes_)
    np.save(f'{seq_folder}/tracks_{start_idx}_{end_idx}/model_tracks.npy', tracks_)

    return start_idx, end_idx, seq_folder, imgfiles


if __name__ == '__main__':

    # parser = argparse.ArgumentParser()
    # parser.add_argument("--img_focal", type=float)
    # parser.add_argument("--video_path", type=str, default='')
    # parser.add_argument("--input_type", type=str, default='file')
    # args = parser.parse_args()

    # detect_track_video(args)

    parser = argparse.ArgumentParser(description="Visualize hand tracking results.")
    parser.add_argument("--video_path", type=str, required=True, help="原始视频文件的路径。")
    args = parser.parse_args()

    # --- 根据 video_path 推断出所有需要的路径 ---
    file = args.video_path
    root = os.path.dirname(file)
    seq = os.path.basename(file).split('.')[0]
    
    seq_folder = os.path.join(root, seq)
    img_folder = os.path.join(seq_folder, 'extracted_images')
    
    # 获取帧的总数以确定轨迹文件夹的名称
    # 注意：这里我们假设 detect_track_video 处理了整个视频
    # 如果未来 detect_track_video 支持分段，这里的逻辑需要调整
    try:
        num_frames = len(glob(os.path.join(img_folder, '*.jpg')))
        if num_frames == 0:
             print("错误: 找不到抽取的帧，请先运行 detect_track_video.py")
             exit()
    except Exception as e:
        print(f"无法确定帧数: {e}")
        exit()

    track_folder_name = f'tracks_0_{num_frames}'
    track_file = os.path.join(seq_folder, track_folder_name, 'model_tracks.npy')
    
    # 定义可视化结果的输出文件夹
    output_folder = os.path.join(seq_folder, 'visualized_tracks')

    # --- 调用可视化函数 ---
    visualize_tracks(img_folder, track_file, output_folder)

    # --- (可选) 将可视化后的图片合成为视频 ---
    print("\n--- 可选步骤: 合成视频 ---")
    output_video_path = os.path.join(seq_folder, f'{seq}_tracked.mp4')
    # 获取图像尺寸
    first_img = cv2.imread(os.path.join(output_folder, '0000.jpg'))
    if first_img is not None:
        height, width, _ = first_img.shape
        ffmpeg_command = [
            'ffmpeg', '-y', '-framerate', '30', '-i',
            os.path.join(output_folder, '%04d.jpg'),
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-s', f'{width}x{height}',
            output_video_path
        ]
        print("正在使用以下FFmpeg命令合成视频:")
        print(" ".join(ffmpeg_command))
        try:
            import subprocess
            subprocess.run(ffmpeg_command, check=True)
            print(f"视频已成功合成: {output_video_path}")
        except Exception as e:
            print(f"视频合成失败: {e}")
            print("请确保你已经安装了 ffmpeg 并将其添加到了系统路径。")
    else:
        print("找不到可视化后的图片，跳过视频合成。")