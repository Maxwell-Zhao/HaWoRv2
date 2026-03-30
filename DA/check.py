import json

# 文件路径
json_path = '/mnt/damovl/yumingj/robotics_data/SomethingSomethingv2/short_cap_v1.json'

with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"成功读取，条数：{len(data)}\n")

# 打印前 10 个数据
# 假设 data 是一个列表 (list)
if isinstance(data, list):
    for i, item in enumerate(data[:10]):
        print(f"--- 第 {i+1} 条 ---")
        # indent=4 让输出带缩进，ensure_ascii=False 保证中文/特殊字符正常显示
        print(json.dumps(item, indent=4, ensure_ascii=False))
        print("-" * 40)
# 如果 data 是个字典 (dict)
elif isinstance(data, dict):
    keys = list(data.keys())[:10]
    for i, key in enumerate(keys):
        print(f"--- 键: {key} ---")
        print(json.dumps(data[key], indent=4, ensure_ascii=False))
        print("-" * 40)




