from datasets import load_dataset

# 加载 AIME (通常包含在 AI-MO 的数据集中，或者作为独立子集)
# AIME 的数据源比较杂，推荐使用 AI-MO 整理的版本
dataset = load_dataset("AI-MO/aimo-validation-aime", split="train")