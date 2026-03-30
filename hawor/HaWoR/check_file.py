from pathlib import Path
import os

image_path = Path('/mnt/Ulanqab/haoyu/segmentation_output/EgoDex/')
slam_path = Path('/mnt/Ulanqab/haoyu/megasam_output/EgoDex/')

subfolder_names = [item for item in os.listdir(image_path) if os.path.isdir(os.path.join(image_path, item))]
for subfolder_name in subfolder_names:
  image_subfolder_path = os.path.join(image_path, subfolder_name)
  subsubfolder_names = [item for item in os.listdir(image_subfolder_path) if os.path.isdir(os.path.join(image_subfolder_path, item))]
  for subsubfolder_name in subsubfolder_names:
    image_subsubfolder_path = os.path.join(image_subfolder_path, subsubfolder_name)
    slam_subsubfolder_path = os.path.join(slam_path, subfolder_name, subsubfolder_name)

    image_file = []
    for item_name in os.listdir(image_subsubfolder_path):
        item_path = os.path.join(image_subsubfolder_path, item_name)
        if os.path.isdir(item_path):
            image_file.append(item_path)

    slam_file = []
    for item_name in os.listdir(slam_subsubfolder_path):
        if item_name.endswith("_hawor_format.npz"):
            item_path = os.path.join(slam_subsubfolder_path, item_name)
            if os.path.isfile(item_path):
                slam_file.append(item_path)
    
    print(subfolder_name, subsubfolder_name, len(image_file), len(slam_file), len(image_file)-len(slam_file))
