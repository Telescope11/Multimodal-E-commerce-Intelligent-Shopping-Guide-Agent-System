import os
# 关键：在所有导入前关闭 PyTorch 安全检查，绕过 Torch 2.6 限制
os.environ["TRANSFORMERS_SAFE_LOAD"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import requests
import torch
import io
import time
import chromadb
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# ================= 配置参数 =================
INPUT_FILE = '/root/autodl-tmp/260305project/cleaned_products.jsonl'
CHROMA_PATH = '/root/autodl-tmp/260305project/data/chroma_db'
BASE_MODEL_DIR = '/root/autodl-tmp/hf_cache/hub/models--openai--clip-vit-base-patch32/snapshots'

BATCH_SIZE = 64      # GPU 批处理大小
NUM_THREADS = 16     # 并行下载线程数
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= 1. 环境准备 =================

def get_model_path():
    if not os.path.exists(BASE_MODEL_DIR):
        raise FileNotFoundError(f"找不到模型目录: {BASE_MODEL_DIR}")
    snapshots = os.listdir(BASE_MODEL_DIR)
    return os.path.join(BASE_MODEL_DIR, snapshots[0])

def load_model():
    path = get_model_path()
    print(f"加载模型: {path} | 设备: {DEVICE}")
    # 设置 local_files_only=True 避免联网
    model = CLIPModel.from_pretrained(path, local_files_only=True).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(path, local_files_only=True)
    model.eval()
    return model, processor

# ================= 2. 多线程下载逻辑 =================

def download_single_image(item):
    url = item.get('imageURLHighRes')
    if not url: return None
    try:
        # 加上 timeout 防止卡死
        resp = requests.get(url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200:
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            return {"item": item, "image": img}
    except:
        pass
    return None

# ================= 3. 特征提取与 ChromaDB 存储 =================

def extract_and_save(model, processor, collection, batch_data):
    if not batch_data: return 0
    
    images = [d['image'] for d in batch_data]
    # 合并文本并截断，CLIP 最大长度为 77 tokens
    texts = [f"{d['item'].get('title', '')} {d['item'].get('description', '')}"[:200] for d in batch_data]
    
    # 准备元数据
    metadatas = [{
        "asin": d['item']['asin'],
        "title": d['item'].get('title', '')[:100],
        "price": float(d['item'].get('price', 0)),
        "category": d['item'].get('category', ''),
        "image_url": d['item'].get('imageURLHighRes', '')
    } for d in batch_data]
    ids = [d['item']['asin'] for d in batch_data]

    with torch.no_grad():
        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        # 提取视觉特征（这是最常用的多模态商品表示）
        image_features = model.get_image_features(pixel_values=inputs['pixel_values'])
        # L2 归一化，确保余弦相似度计算准确
        embeddings = torch.nn.functional.normalize(image_features, p=2, dim=1).cpu().numpy().tolist()

    # 存入 ChromaDB 向量数据库
    collection.add(embeddings=embeddings, metadatas=metadatas, ids=ids)
    return len(ids)

# ================= 4. 主循环 =================

def main():
    # 确保存储目录存在
    os.makedirs(CHROMA_PATH, exist_ok=True)
    
    # 1. 初始化模型和数据库
    model, processor = load_model()
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    # 使用 cosine 空间，适合 CLIP 向量
    collection = client.get_or_create_collection(name="products", metadata={"hnsw:space": "cosine"})

    # 2. 读取数据源
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        all_lines = [json.loads(line) for line in f]
    
    total = len(all_lines)
    success_count = 0
    
    print(f"开始并行处理 {total} 条数据...")
    
    pbar = tqdm(total=total, desc="🚀 提取进度")
    
    # 3. 分块下载并提取（每块 1000 条，平衡内存占用）
    CHUNK_SIZE = 1000
    for i in range(0, total, CHUNK_SIZE):
        chunk = all_lines[i : i + CHUNK_SIZE]
        
        # A. 多线程下载图片 (IO 密集型)
        downloaded_data = []
        with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
            results = list(executor.map(download_single_image, chunk))
            downloaded_data = [r for r in results if r is not None]
        
        # B. GPU 批量提取并存入向量库 (计算密集型)
        for j in range(0, len(downloaded_data), BATCH_SIZE):
            mini_batch = downloaded_data[j : j + BATCH_SIZE]
            processed_num = extract_and_save(model, processor, collection, mini_batch)
            success_count += processed_num
            
        pbar.update(len(chunk))
        pbar.set_postfix({"In_DB": success_count, "Batch_Size": BATCH_SIZE})

    pbar.close()
    print(f"\n{'='*40}")
    print(f"✅ 完成！")
    print(f"成功存入向量库: {success_count} 条")
    print(f"数据库路径: {CHROMA_PATH}")
    print(f"{'='*40}")

if __name__ == "__main__":
    main()