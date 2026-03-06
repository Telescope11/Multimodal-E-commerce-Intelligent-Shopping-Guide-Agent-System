import json

dataset_info = {
  "my_intent_data": {
    "file_name": "/root/autodl-tmp/260305project/intent_train_data.jsonl",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output"
    }
  }
}

# 读取原有的配置并合并
with open("data/dataset_info.json", "r", encoding="utf-8") as f:
    old_data = json.load(f)

old_data.update(dataset_info)

with open("data/dataset_info.json", "w", encoding="utf-8") as f:
    json.dump(old_data, f, indent=2, ensure_ascii=False)

print("✅ 数据集已成功注册到 LLaMA-Factory")