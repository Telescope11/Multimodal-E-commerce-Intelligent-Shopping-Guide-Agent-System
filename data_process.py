import json
import gzip
import os
from tqdm import tqdm

# ================= 1. 配置参数 =================
MAX_ITEMS_PER_CATEGORY = 30000  
OUTPUT_FILE = 'cleaned_products.jsonl'

# 文件列表与类目映射
CATEGORY_MAPPING = {
    'meta_Electronics.jsonl.gz': 'Electronics',
    'meta_Clothing_Shoes_and_Jewelry.jsonl.gz': 'Clothing',
    'meta_Home_and_Kitchen.jsonl.gz': 'Home'
}

# ================= 2. 核心清洗函数 =================

def parse_price(price_raw):
    """
    清洗规则：处理 2023 版 float 类型或字符串类型价格
    """
    if price_raw is None:
        return None
    try:
        # 如果已经是 float 
        if isinstance(price_raw, (int, float)):
            return float(price_raw)
        # 如果是字符串 
        price_str = str(price_raw).replace('$', '').replace(',', '').strip()
        return float(price_str.split('-')[0])
    except:
        return None

def parse_hi_res_image(images_list):
    """
    清洗规则：从 images 列表的第一个字典中提取 hi_res
    """
    if not images_list or not isinstance(images_list, list):
        return None
    
    first_img_entry = images_list[0]
    if isinstance(first_img_entry, dict):
        # 按照扫描结果，提取 'hi_res'
        return first_img_entry.get('hi_res') or first_img_entry.get('large')
    return None

def format_description(desc_raw):
    """
    清洗规则：合并描述列表
    """
    if not desc_raw:
        return ""
    if isinstance(desc_raw, list):
        return " ".join([str(item).strip() for item in desc_raw if item]).strip()
    return str(desc_raw).strip()

# ================= 3. 主处理逻辑 =================

def main():
    category_counts = {cat: 0 for cat in CATEGORY_MAPPING.values()}
    total_written = 0

    print(f" 结构对齐完成，开始清洗...")
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as out_f:
        for file_name, category_label in CATEGORY_MAPPING.items():
            if not os.path.exists(file_name):
                print(f" 缺失文件: {file_name}")
                continue
            
            print(f"\n处理类目: {category_label}")
            
            with gzip.open(file_name, 'rt', encoding='utf-8') as f:
                
                pbar = tqdm(desc=f"Scanning {category_label}", unit=" lines")
                
                for line in f:
                    pbar.update(1)
                    
                    # 采样限制
                    if category_counts[category_label] >= MAX_ITEMS_PER_CATEGORY:
                        break
                    
                    try:
                        item = json.loads(line)
                        
                        # 1. 提取 ASIN (优先 parent_asin)
                        asin = item.get('parent_asin') or item.get('asin')
                        
                        # 2. 提取并过滤标题
                        title = item.get('title', '').strip()
                        
                        # 3. 提取价格 (处理扫描到的 float/None)
                        price = parse_price(item.get('price'))
                        
                        # 4. 提取图片 (从 images 字典中提取 hi_res)
                        image_url = parse_hi_res_image(item.get('images'))
                        
                        # 核心过滤逻辑
                        if asin and title and price is not None and image_url:
                            description = format_description(item.get('description'))
                            
                            cleaned_record = {
                                "asin": asin,
                                "title": title,
                                "price": price,
                                "imageURLHighRes": image_url, # 保持输出字段名为需求要求的
                                "description": description,
                                "category": category_label
                            }
                            
                            out_f.write(json.dumps(cleaned_record, ensure_ascii=False) + '\n')
                            category_counts[category_label] += 1
                            total_written += 1
                            
                    except:
                        continue
                pbar.close()

    print("\n" + "="*40)
    print("数据清洗成功！")
    print(f" 统计结果: {category_counts}")
    print(f" 已保存至: {OUTPUT_FILE}")
    print("="*40)

if __name__ == "__main__":
    main()