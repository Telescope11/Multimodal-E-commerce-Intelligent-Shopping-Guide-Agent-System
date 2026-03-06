import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import CLIPModel, CLIPProcessor

model_id = "openai/clip-vit-base-patch32"
# 加上 use_safetensors=True 即可规避那个安全检查报错
model = CLIPModel.from_pretrained(model_id, use_safetensors=True)
processor = CLIPProcessor.from_pretrained(model_id)

print("模型加载成功！")