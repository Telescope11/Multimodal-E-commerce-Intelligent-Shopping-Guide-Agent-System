import json
import time
import os
import random
import asyncio
import httpx
from datetime import datetime
from tqdm.asyncio import tqdm

# ================= 配置参数 =================
API_KEY = "ebe7694ca38a4daf9454fbc713d08d3d.Ju3RtFEw0V2EM5xs"
MODEL_NAME = "glm-4-flash"
OUTPUT_FILE = "intent_train_data.jsonl"
TOTAL_SAMPLES = 2000
CONCURRENT_REQUESTS = 5  # 考虑到 RPM 限制，设为 5-10
SAMPLES_PER_CALL = 5    # 每次请求生成 5 条，提高效率

INTENTS = ["search_product", "price_filter", "compare", "ask_attribute", "chitchat"]
SLOTS = {
    "price_max": "价格上限（数字）",
    "price_min": "价格下限（数字）",
    "color": "颜色",
    "brand": "品牌",
    "category": "商品类目",
    "feature": "功能特性（如蓝牙、热插拔、降噪等）"
}

# ================= Prompt 模板 =================
SYSTEM_PROMPT = f"""你是一个电商对话数据生成器。你的任务是为意图识别模型生成微调数据。
意图类型：{', '.join(INTENTS)}
实体槽位：{json.dumps(SLOTS, ensure_ascii=False)}

要求：
1. 语言自然、口语化，模拟真实的淘宝/京东用户。
2. 句式多样：包含简短碎碎念、长难句、反问句、错别字（少量）等。
3. 搜索意图必须携带1-2个槽位。闲聊意图槽位为空。
4. 严格返回 JSON 列表格式。"""

USER_PROMPT_TEMPLATE = """生成 {count} 条新的数据。
当前意图分布重点：{target_intents}
确保数据不重复，模拟{scenario}场景（例如：深夜购物、帮朋友挑礼物、比价纠结中）。
请按此 JSONL 格式返回：
{{"instruction": "分析用户意图并提取关键信息", "input": "用户的话", "output": {{"intent": "意图", "slots": {{}}, "reasoning": "推理逻辑"}}}}"""

# ================= 核心功能 =================

class DataGenerator:
    def __init__(self):
        self.stats = {intent: 0 for intent in INTENTS}
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=60.0
        )

    async def generate_batch(self, count):
        """调用 API 批量生成数据"""
        # 动态平衡意图
        target = random.sample(INTENTS, 2)
        scenario = random.choice(["追求性价比", "急用快递", "数码发烧友", "送礼咨询", "语气生硬", "非常客气"])
        
        prompt = USER_PROMPT_TEMPLATE.format(count=count, target_intents=target, scenario=scenario)
        
        try:
            response = await self.client.post(
                "https://open.bigmodel.cn/api/paas/v4/chat/completions",
                json={
                    "model": MODEL_NAME,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt}
                    ],
                    "response_format": {"type": "json_object"}
                }
            )
            res_data = response.json()
            content = res_data['choices'][0]['message']['content']
            
            # 解析内容
            raw_list = json.loads(content)
            # 兼容不同 API 返回的 key
            items = raw_list if isinstance(raw_list, list) else list(raw_list.values())[0]
            
            valid_items = []
            for item in items:
                if all(k in item for k in ["instruction", "input", "output"]):
                    valid_items.append(item)
                    self.stats[item['output']['intent']] = self.stats.get(item['output']['intent'], 0) + 1
            return valid_items
        except Exception as e:
            # print(f"Batch Error: {e}")
            return []

    def save_data(self, items):
        with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

    async def run(self):
        print(f"开始生成 {TOTAL_SAMPLES} 条意图识别数据...")
        pbar = tqdm(total=TOTAL_SAMPLES)
        
        current_count = 0
        while current_count < TOTAL_SAMPLES:
            tasks = [self.generate_batch(SAMPLES_PER_CALL) for _ in range(CONCURRENT_REQUESTS)]
            batch_results = await asyncio.gather(*tasks)
            
            for items in batch_results:
                if items:
                    self.save_data(items)
                    current_count += len(items)
                    pbar.update(len(items))
            
            # 质量控制检查
            if current_count % 100 < (CONCURRENT_REQUESTS * SAMPLES_PER_CALL):
                print(f"\n 当前分布: {self.stats}")
            
            await asyncio.sleep(0.5) # 避开 Rate Limit
            
        pbar.close()
        await self.client.aclose()
        self.print_report()

    def print_report(self):
        print("\n" + "="*40)
        print(" 数据生成完成报告")
        print(f"总数: {sum(self.stats.values())}")
        for intent, count in self.stats.items():
            print(f"- {intent.ljust(15)}: {count}")
        print(f"结果已存至: {OUTPUT_FILE}")
        print("="*40)

if __name__ == "__main__":
    generator = DataGenerator()
    asyncio.run(generator.run())