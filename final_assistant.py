#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    CLIPProcessor,
    CLIPModel
)
from peft import PeftModel
import chromadb
import json
from transformers import BitsAndBytesConfig

# ===============================
# 配置
# ===============================

QWEN_PATH = "/root/autodl-tmp/qwen-7b"
LORA_PATH = "/root/autodl-tmp/260305project/qwen_intent_lora_result"

CLIP_PATH = "/root/autodl-tmp/hf_cache/hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

CHROMA_PATH = "/root/autodl-tmp/260305project/data/chroma_db"
COLLECTION_NAME = "products"


# ===============================
# 工具函数
# ===============================

def clean_keyword(x):
    if not x:
        return None

    blacklist = [
        "unknown", "未知", "none", "null", "无", "其他", "NA"
    ]

    if x.lower() in blacklist:
        return None

    if len(x.strip()) == 0:
        return None

    return x.strip()


def build_search_text(slots, original_query):
    keywords = []

    for key in ["color", "category", "feature", "brand"]:
        if key in slots:
            val = clean_keyword(slots[key])
            if val:
                keywords.append(val)

    if len(keywords) == 0:
        return original_query

    return " ".join(keywords)


# ===============================
# 主模型类
# ===============================

class MultimodalShoppingAssistant:

    def __init__(self):

        print("初始化多模态智能购物助手...")

        # -------- Intent Model --------

        self.tokenizer = AutoTokenizer.from_pretrained(
            QWEN_PATH,
            trust_remote_code=True,
            use_fast=False
        )

        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            QWEN_PATH,
            device_map="auto",
            quantization_config=bnb_config,
            torch_dtype=torch.float16,
            trust_remote_code=True
        )

        self.intent_model = PeftModel.from_pretrained(
            base_model,
            LORA_PATH
        )

        # 稳定推理模式
        self.intent_model = self.intent_model.merge_and_unload()
        self.intent_model.eval()

        print("意图识别模型加载完成")

        # -------- CLIP --------

        print("加载 CLIP 模型...")

        self.clip_model = CLIPModel.from_pretrained(CLIP_PATH).cuda()
        self.clip_processor = CLIPProcessor.from_pretrained(CLIP_PATH)

        self.clip_model.eval()

        print("CLIP 模型加载完成")

        # -------- Vector DB --------

        print("连接 ChromaDB...")

        self.chroma_client = chromadb.PersistentClient(
            path=CHROMA_PATH
        )

        self.collection = self.chroma_client.get_collection(
            name=COLLECTION_NAME
        )

        print(f"数据库商品数量: {self.collection.count()}")
        # 在 MultimodalShoppingAssistant 的 __init__ 里
        from image_agent import ImageCaptionAgent
        self.image_agent = ImageCaptionAgent(self.clip_model, self.clip_processor)


    # ===============================
    # 意图识别
    # ===============================

    def extract_intent(self, user_query):

        prompt = f"""
<|im_start|>system
你是专业购物意图识别模型。

任务：
判断用户是否有购买商品的意图，并提取商品属性。

规则：

1. 如果用户表达购买需求，intent必须是：
search_product

2. slot字段包括：
color, category, feature, brand

3. 所有slot值必须是英文。

4. 严禁输出：
unknown / 未知 / 无 / none / null / 其他

5. 如果无法识别slot，不要输出该字段。

6. 输出必须是严格JSON。

用户输入：
{user_query}

直接输出JSON：
<|im_end|>
<|im_start|>assistant
"""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.intent_model.device)

        with torch.no_grad():

            outputs = self.intent_model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.01,
                top_p=0.95,
                do_sample=False
            )

        response = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        try:
            json_start = response.find("{")
            json_end = response.rfind("}") + 1

            if json_start == -1:
                return {"intent": "unknown", "slots": {}}

            json_str = response[json_start:json_end]

            return json.loads(json_str)

        except:
            return {"intent": "unknown", "slots": {}}


    # ===============================
    # CLIP 检索
    # ===============================

    def search_by_text(self, search_text, n_results=5):

        inputs = self.clip_processor(
            text=[search_text],
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.clip_model.device)

        with torch.no_grad():

            outputs = self.clip_model.get_text_features(**inputs)

            if not isinstance(outputs, torch.Tensor):

                if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                    text_features = outputs.pooler_output
                else:
                    text_features = outputs.last_hidden_state[:, 0]

            else:
                text_features = outputs

            text_features = torch.nn.functional.normalize(
                text_features,
                p=2,
                dim=-1
            )

        query_vector = text_features.cpu().numpy()[0].tolist()

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            include=["metadatas", "distances"]
        )

        return results


    # ===============================
    # 主流程
    # ===============================

    def chat(self, user_query):

        print(f"\n{'='*60}")
        print(f"用户: {user_query}")
        print(f"{'='*60}")

        intent_data = self.extract_intent(user_query)

        print("意图识别结果:", json.dumps(intent_data, ensure_ascii=False))

        if intent_data.get("intent") != "search_product":
            print("抱歉，我目前只能帮您搜索商品。")
            return []

        slots = intent_data.get("slots", {})

        search_text = build_search_text(
            slots,
            user_query
        )

        print("搜索关键词:", search_text)

        results = self.search_by_text(search_text)

        print("\n为您找到以下商品:")
        print("-" * 60)

        if results and results.get("metadatas"):

            for i, (meta, dist) in enumerate(
                    zip(results["metadatas"][0],
                        results["distances"][0]),
                    1):

                similarity = 1 - dist

                print(f"{i}. {meta.get('title','未知商品')}")
                print(f"   价格: {meta.get('price','未知')}")
                print(f"   相似度: {similarity:.2%}")
                print(f"   图片: {meta.get('image_url','无')}")
                print("-" * 60)

        else:
            print("未找到相关商品")

        return results

    def handle_image(self, image_path):
        print(f"正在分析图片: {image_path}")
        
        # 1. 调用图片 Agent 识图
        image_info = self.image_agent.describe(image_path)
        
        # 2. 将图片属性转为搜索文本
        # 复用 build_search_text 函数
        search_text = build_search_text(image_info, "image query")
        
        print(f"识别到属性并搜索: {search_text}")
        
        # 3. 复用search_by_text 检索
        return self.search_by_text(search_text)


# ===============================
# 启动
# ===============================

if __name__ == "__main__":
    assistant = MultimodalShoppingAssistant()

    while True:
        q = input("\n请输入需求或图片路径 >> ").strip()

        if q.lower() in ["quit", "exit", "q"]:
            break

        # 判断：如果输入的是一个存在的文件路径且是图片
        if os.path.exists(q) and q.lower().endswith(('.jpg', '.png', '.jpeg')):
            # 调用新写的图片处理函数
            results = assistant.handle_image(q)
        else:
            # 维持纯文本 chat 逻辑
            assistant.chat(q)