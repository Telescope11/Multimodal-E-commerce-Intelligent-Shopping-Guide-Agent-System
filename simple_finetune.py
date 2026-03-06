import os
import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType

# ================= 核心配置 =================
# 1. 请把这里换成你服务器上 Qwen 文件夹的准确路径！
MODEL_PATH = "/root/autodl-tmp/qwen-7b" 
DATA_PATH = "intent_train_data.jsonl"
OUTPUT_DIR = "./qwen_intent_lora_result"

# ================= 1. 数据预处理 =================
def load_data():
    data = []
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            # 这里的格式必须和微调数据的结构对应
            prompt = f"{item['instruction']}\n输入：{item['input']}\n输出："
            # 我们只让模型预测 output 部分的内容
            response = json.dumps(item['output'], ensure_ascii=False)
            data.append({"prompt": prompt, "response": response})
    return Dataset.from_list(data)

print(f"正在从本地加载分词器: {MODEL_PATH}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

def process_func(example):
    MAX_LENGTH = 512
    instruction = tokenizer(example["prompt"], add_special_tokens=False)
    response = tokenizer(example["response"], add_special_tokens=False)
    
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.eos_token_id]
    # label 中 instruction 部分用 -100 忽略，只计算 response 的 Loss
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.eos_token_id]
    
    return {"input_ids": input_ids[:MAX_LENGTH], "labels": labels[:MAX_LENGTH]}

# ================= 2. 加载模型与 LoRA =================
print(f"正在加载本地模型权重...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, 
    torch_dtype=torch.bfloat16, 
    device_map="auto",
    local_files_only=True  # 强制不联网，只读本地
)

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False,
    r=16,          # 秩设为16，兼顾效果与显存
    lora_alpha=32,
    lora_dropout=0.1
)
model = get_peft_model(model, config)
model.print_trainable_parameters() # 打印可训练参数占比

# ================= 3. 训练参数设定 =================
dataset = load_data().map(process_func, remove_columns=["prompt", "response"])

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,   # 显存够可以改8
    gradient_accumulation_steps=4,   # 累计梯度，相当于等效 batch size = 16
    logging_steps=10,
    num_train_epochs=3,              # 跑3轮数据
    save_steps=100,
    learning_rate=1e-4,              # 微调常用学习率
    gradient_checkpointing=True,     # 节省显存大招
    fp16=False,                      # 既然是 Qwen2.5，建议用 bf16
    bf16=True,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
)

# ================= 4. 启动 =================
print("🚀 准备就绪，开始微调意图识别模型...")
trainer.train()
trainer.save_model(OUTPUT_DIR)
print(f"✅ 任务完成！LoRA 权重已保存至: {OUTPUT_DIR}")