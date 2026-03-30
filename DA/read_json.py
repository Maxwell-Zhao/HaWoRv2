# import json

# # 文件路径
# file_path = '/mnt/rynnbot_shanghai/haoyu/Depth-Anything-3/egodex.json'

# data = []
# try:
#     with open(file_path, 'r', encoding='utf-8') as f:
#         # 逐行读取 .jsonl 文件
#         for line in f:
#             line = line.strip()
#             if line:  # 跳过空行
#                 data.append(json.loads(line))
    
#     print('总数据条数:', len(data))

#     # 获取前 20 条
#     first_20 = data[:20]
    
#     # 打印前 20 条
#     for i, item in enumerate(first_20):
#         print(f"--- 第 {i+1} 条数据 ---")
#         # 使用 indent=4 让输出格式更美观
#         print(json.dumps(item, indent=4, ensure_ascii=False))

# except FileNotFoundError:
#     print(f"错误：找不到文件 {file_path}")
# except json.JSONDecodeError as e:
#     print(f"错误：文件中某一行不是有效的 JSON 格式: {e}")
# except Exception as e:
#     print(f"发生错误：{e}")


import json

file_path = '/mnt/damovl/yumingj/robotics_data/SomethingSomethingv2/short_cap_v1.json'

try:
    with open(file_path, 'r', encoding='utf-8') as f:
        # 一次性读取整个 JSON 数组
        video_list = json.load(f)
    
    # 将 ["路径1", ...] 转换为 [{"video": "路径1"}, ...] 格式以适配 DA3 脚本
    data = [{"video": path} for path in video_list]
    
    print('总数据条数:', len(data))
    print("第一条示例:", data[0])

except Exception as e:
    print(f"发生错误：{e}")


