import json
import re
import sys
import contextlib
import io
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

MODEL_NAME = "gpt-3.5-turbo" 

# 建议先测试 20 条
MAX_SAMPLES = 100

# 并发数
NUM_THREADS = 5
# ===========================================

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def get_humaneval_data():
    """加载 HumanEval 数据集"""
    # dataset = load_dataset("openai_humaneval", split="test") # 旧版
    # 如果 hugginface 连接慢，可以用下面的方式，或者保持你原来的
    try:
        dataset = load_dataset("openai_humaneval", split="test")
    except:
        print("尝试从 HuggingFace 镜像加载...")
        dataset = load_dataset("openai_humaneval", split="test", trust_remote_code=True)
    return dataset

def clean_code_output(model_output):
    """
    清洗模型输出，提取代码块
    """
    # 1. 尝试提取 Markdown ```python ... ```
    pattern = r"```python\s*(.*?)\s*```"
    matches = re.findall(pattern, model_output, re.DOTALL)
    if matches:
        return matches[0]
    
    # 2. 尝试提取 ``` ... ```
    pattern_generic = r"```\s*(.*?)\s*```"
    matches_generic = re.findall(pattern_generic, model_output, re.DOTALL)
    if matches_generic:
        return matches_generic[0]

    return model_output

def call_llm_for_code(prompt):
    """请求 API 生成代码"""
    
    # === 修改点 1：改变 Prompt 策略 ===
    # 强制模型输出完整的函数，包括 def 定义。这样模型会自动处理缩进。
    system_prompt = (
        "You are an expert Python programmer. "
        "Please complete the provided function. "
        "You MUST output the FULL FUNCTION definition, including the 'def' line and correct indentation. "
        "Do not output usage examples or explanations, just the code."
    )
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2 
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"API Error: {e}")
        return ""

def check_correctness(sample, completion):
    """
    执行验证
    """
    original_prompt = sample['prompt']
    test_code = sample['test']
    entry_point = sample['entry_point']
    
    # 清洗输出
    code_body = clean_code_output(completion)
    
    # === 修改点 2：更智能的代码拼接 ===
    # HumanEval 的 prompt 通常包含 import 语句 (如: from typing import List)
    # 我们需要保留 imports，然后接上模型生成的完整函数。
    
    # 1. 提取原始 prompt 中的 import 语句
    imports = []
    for line in original_prompt.split('\n'):
        if line.startswith('import') or line.startswith('from'):
            imports.append(line)
    header_imports = "\n".join(imports) + "\n"

    # 2. 拼接最终代码
    # 如果模型很听话输出了 def func...，我们直接用 header_imports + code_body
    # 如果模型还是只输出了没有缩进的 body，我们做个兜底
    
    if f"def {entry_point}" in code_body:
        # 模型输出了完整的函数，完美
        full_code = header_imports + "\n" + code_body
    else:
        # 兜底：模型没输出 def，我们手动缩进并拼接 (应对之前的错误)
        # 给每一行加 4 个空格的缩进
        indented_body = "\n".join(["    " + line for line in code_body.split('\n')])
        full_code = original_prompt + "\n" + indented_body

    # 3. 加上测试用例
    full_code_with_test = full_code + "\n\n" + test_code + f"\ncheck({entry_point})"

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec_globals = {}
            # 引入基本的库，防止模型忘记写 import
            exec("import math\nimport re\nfrom typing import List, Tuple, Optional, Dict, Any", exec_globals)
            exec(full_code_with_test, exec_globals)
        return True, ""
    except Exception as e:
        return False, str(e)

def evaluate_single_sample(sample):
    prompt = sample['prompt']
    model_output = call_llm_for_code(prompt)
    is_pass, error_msg = check_correctness(sample, model_output)
    
    return {
        "task_id": sample['task_id'],
        "is_pass": is_pass,
        "error_msg": error_msg,
        "model_output": model_output # 保存下来方便 debug
    }

def main():
    dataset = get_humaneval_data()
    
    if MAX_SAMPLES:
        data_to_test = dataset.select(range(MAX_SAMPLES))
    else:
        data_to_test = dataset

    results = []
    pass_count = 0
    
    print(f"开始测试 HumanEval (修正版)，模型: {MODEL_NAME}，样本量: {len(data_to_test)}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = [executor.submit(evaluate_single_sample, sample) for sample in data_to_test]
        
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(data_to_test)):
            res = future.result()
            results.append(res)
            if res['is_pass']:
                pass_count += 1

    acc = pass_count / len(data_to_test)
    print(f"\n================ 测试完成 ================")
    print(f"Pass@1 准确率: {acc:.2%} ({pass_count}/{len(data_to_test)})")
    
    output_file = f"humaneval_{MODEL_NAME}_results.jsonl"
    with open(output_file, "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            
    print(f"详细结果已保存至: {output_file}")

if __name__ == "__main__":
    main()
# 结果：
# 用gpt-3.5-turbo测了20个，准确率90%。
# 用gpt-3.5-turbo测了100个，准确率79%。