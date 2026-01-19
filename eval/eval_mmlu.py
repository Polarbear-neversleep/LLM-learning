import json
import re
import time
import concurrent.futures
from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm
import os
import dotenv

dotenv.load_dotenv()
# ================= 配置区域 =================
# 1. API Key 和 Base URL
API_KEY =  os.getenv("API_KEY") 
BASE_URL = os.getenv("BASE_URL") # CloseAI 

# 2. 模型名称
MODEL_NAME = "gpt-4o-mini"

# 3. 选择你想测试的学科 (MMLU 有 57 个学科)
# 建议先测这几个代表性的：
# 'global_facts': 常识 (简单)
# 'college_computer_science': 大学计算机 (专业)
# 'elementary_mathematics': 小学数学 (逻辑)
SUBJECTS = ['global_facts', 'college_computer_science']

# 4. 测试样本数量
SAMPLES_PER_SUBJECT = 100

# 5. 并发线程数
NUM_THREADS = 5
# ===========================================

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# 映射字典：将数字答案转换为字母
CHOICE_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}

def format_question(sample):
    """
    将数据格式化为 Prompt。
    MMLU 样本包含: 'question', 'choices' (list), 'answer' (0-3)
    """
    question = sample['question']
    options = sample['choices']
    
    # 构造选项文本
    options_text = ""
    for idx, opt in enumerate(options):
        letter = CHOICE_MAP[idx]
        options_text += f"{letter}. {opt}\n"
        
    # 构造最终 Prompt
    # 这里的技巧是：Zero-shot (零样本) 测试，要求模型直接给出字母
    prompt = (
        f"Question: {question}\n"
        f"{options_text}\n"
        f"Answer the question by choosing the correct letter (A, B, C, or D).\n"
        f"Output just the letter key as the final answer."
    )
    return prompt

def extract_answer_letter(text):
    """
    从模型输出中提取 A/B/C/D
    """
    # 常见情况处理：
    # 1. 模型只输出 "A"
    # 2. 模型输出 "The answer is B."
    # 3. 模型输出 "**Answer: C**"
    
    # 简单的正则：寻找单独出现的 A-D，或者 "Answer: X" 模式
    # 这里我们使用一种稍微宽容的正则，提取最后出现的 A-D
    matches = re.findall(r"(?i)\b([A-D])\b", text)
    if matches:
        return matches[-1].upper()
    return None

def call_llm(prompt):
    """调用 API"""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Please answer the multiple-choice question directly."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1 # 做选择题，温度要低，越确定越好
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"API Error: {e}")
        return ""

def evaluate_single_sample(sample, subject):
    """测试单条数据"""
    prompt = format_question(sample)
    
    # 获取标准答案字母
    gt_idx = sample['answer']
    gt_letter = CHOICE_MAP[gt_idx]
    
    # 模型推理
    model_output = call_llm(prompt)
    
    # 提取预测
    pred_letter = extract_answer_letter(model_output)
    
    # 判定
    is_correct = (pred_letter == gt_letter)
    
    return {
        "subject": subject,
        "question": sample['question'],
        "prompt": prompt,
        "gt_letter": gt_letter,
        "model_output": model_output,
        "pred_letter": pred_letter,
        "is_correct": is_correct
    }

def main():
    all_results = []
    
    print(f"准备开始测试 MMLU，包含学科: {SUBJECTS}")
    
    # 遍历每个学科
    for subject in SUBJECTS:
        print(f"\n正在加载学科: {subject} ...")
        try:
            # 加载 dataset (huggingface id: cais/mmlu)
            dataset = load_dataset("cais/mmlu", subject, split="test")
        except Exception as e:
            print(f"无法加载学科 {subject}: {e}")
            continue

        # 抽样
        if SAMPLES_PER_SUBJECT:
            data_to_test = dataset.select(range(min(len(dataset), SAMPLES_PER_SUBJECT)))
        else:
            data_to_test = dataset
            
        print(f"学科 {subject} - 样本数: {len(data_to_test)} - 开始推理...")
        
        subject_results = []
        subject_correct = 0
        
        # 并发执行
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
            # 这里的 future 需要把 subject 传进去方便记录
            futures = [executor.submit(evaluate_single_sample, sample, subject) for sample in data_to_test]
            
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(data_to_test)):
                res = future.result()
                subject_results.append(res)
                all_results.append(res)
                if res['is_correct']:
                    subject_correct += 1
        
        # 当前学科统计
        acc = subject_correct / len(data_to_test)
        print(f"学科 [{subject}] 准确率: {acc:.2%}")

    # 保存总结果
    output_file = f"mmlu_{MODEL_NAME}_results.jsonl"
    with open(output_file, "w", encoding="utf-8") as f:
        for res in all_results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            
    print(f"\n测试结束，详细结果已保存至 {output_file}")
    
    # 计算总平均分
    if all_results:
        total_acc = sum(1 for r in all_results if r['is_correct']) / len(all_results)
        print(f"===> 所有测试学科的平均准确率: {total_acc:.2%}")

if __name__ == "__main__":
    main()
# 结果：
# gpt-4o-mini在通识问题上准确50%
# gpt-4o-mini在大学计算机问题上准确70%