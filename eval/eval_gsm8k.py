import re
import json
import time
import concurrent.futures
from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm
import dotenv
import os

# ================= 配置区域 (请修改这里) =================
dotenv.load_dotenv()  
# 1. API Key 和 Base URL
API_KEY =  os.getenv("API_KEY") 
BASE_URL = os.getenv("BASE_URL") # CloseAI 

# 2. 模型名称
MODEL_NAME = "gpt-4o-mini"  # 或 "gpt-4", "deepseek-chat" 等

# 3. 测试样本数量,可以设为 None (跑全量) 或 200 (跑一部分)
MAX_SAMPLES = 100

# 4. 并发线程数,但注意 API 速率限制
NUM_THREADS = 5
# =======================================================

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def get_gsm8k_data():
    """下载并加载 GSM8K 数据集"""
    print("正在加载 GSM8K 数据集...")
    dataset = load_dataset("gsm8k", "main", split="test")
    print(f"数据集加载完成，共 {len(dataset)} 条数据。")
    return dataset

def extract_answer_number(text):
    """
    从文本中提取最后一个数字作为答案。
    """
    # 移除逗号 (例如 1,000 -> 1000)
    text = text.replace(',', '')
    # 匹配整数或小数
    matches = re.findall(r'-?\d+\.?\d*', text)
    if matches:
        return matches[-1] # 假设最后一个数字是答案
    return None

def call_llm(question):
    """调用大模型 API"""
    # GSM8K 经典 Prompt：Let's think step by step
    prompt = f"Question: {question}\nLet's think step by step, and put the final answer after '####'."
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that solves math problems."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7 
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"API Error: {e}")
        return ""

def evaluate_single_sample(sample):
    """测试单条数据"""
    question = sample['question']
    gt_raw = sample['answer'] 
    
    gt_number = extract_answer_number(gt_raw.split("####")[-1])
    model_output = call_llm(question)
    pred_number = extract_answer_number(model_output)
    is_correct = False
    if gt_number and pred_number:
        try:
            if abs(float(gt_number) - float(pred_number)) < 1e-6:
                is_correct = True
        except ValueError:
            is_correct = False

    return {
        "question": question,
        "gt_text": gt_raw,
        "gt_number": gt_number,
        "model_output": model_output,
        "pred_number": pred_number,
        "is_correct": is_correct
    }

def main():
    dataset = get_gsm8k_data()
    
    if MAX_SAMPLES:
        data_to_test = dataset.select(range(MAX_SAMPLES))
    else:
        data_to_test = dataset

    results = []
    correct_count = 0
    
    print(f"开始测试，模型: {MODEL_NAME}，样本量: {len(data_to_test)}，线程数: {NUM_THREADS}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = [executor.submit(evaluate_single_sample, sample) for sample in data_to_test]
        # 使用 tqdm 显示进度
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(data_to_test)):
            res = future.result()
            results.append(res)
            if res['is_correct']:
                correct_count += 1

    # 计算准确率
    accuracy = correct_count / len(data_to_test)
    print(f"\n================ 测试完成 ================")
    print(f"模型: {MODEL_NAME}")
    print(f"准确率: {accuracy:.2%} ({correct_count}/{len(data_to_test)})")

    output_file = f"gsm8k_{MODEL_NAME}_results.jsonl"
    with open(output_file, "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
# 结果：gpt-4o-mini准确率90%
