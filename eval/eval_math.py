from datasets import load_dataset

# 加载 MATH 数据集
dataset = load_dataset("lighteval/MATH", "all", split="test")