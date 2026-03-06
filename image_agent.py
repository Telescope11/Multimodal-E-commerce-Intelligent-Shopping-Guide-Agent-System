import torch
from PIL import Image

class ImageCaptionAgent:
    def __init__(self, clip_model, clip_processor):
        # 复用主程序传进来的资源
        self.model = clip_model
        self.processor = clip_processor
        # 自动识别设备
        self.device = next(clip_model.parameters()).device

    def _classify(self, image, labels, prefix="a photo of "):
        """核心推理逻辑：让 CLIP 在一堆标签里选出最像的一个"""
        # 构造描述句，例如 ["a photo of black", "a photo of white"...]
        texts = [prefix + label for label in labels]
        
        inputs = self.processor(
            text=texts,
            images=image,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            # 计算图片和每个文本标签的相似度
            logits_per_image = outputs.logits_per_image 
            probs = logits_per_image.softmax(dim=1) 
            
        # 选出概率最大的那个
        best_idx = probs.argmax().item()
        return labels[best_idx]

    def describe(self, image_path):
        try:
            image = Image.open(image_path).convert("RGB")
            
            # 1. 先进行大类识别 (决定是看衣服还是看鞋子)
            main_categories = ["clothing", "shoes", "bags", "hats"]
            main_cat = self._classify(image, main_categories, prefix="a photo of ")
            
            # 2. 根据大类，匹配不同的细分列表
            if main_cat == "clothing":
                sub_types = ["T-shirt", "hoodie", "jacket", "pants", "dress"]
            else:
                sub_types = ["sneakers", "boots", "sandals", "loafers", "flats"]
            
            # 3. 识别颜色和具体的子类
            color_list = ["black", "white", "red", "blue", "green"]
            
            detected_color = self._classify(image, color_list)
            detected_type = self._classify(image, sub_types)
            
            # 4. 组合成最终结果
            return {
                "color": detected_color,
                "category": detected_type,
                "feature": "comfortable"
            }
        except Exception as e:
            print(f" 识别出错: {e}")
            return {}