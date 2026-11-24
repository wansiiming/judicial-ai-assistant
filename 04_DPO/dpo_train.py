# -*- coding: utf-8 -*-
"""实验04 DPO 偏好对齐训练脚本（按指导书配置 + float32 合并模型）"""
import os, sys, json, torch
sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUTPUT_DIR = os.path.join(ROOT, "output", "qwen2.5_0.5b_lora_dpo")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 优先用 SFT 合并模型（float32、CPU 可直接训）
# 回退：Base 模型（若缓存存在）→ Instruct 模型
def find_base_model():
    from huggingface_hub import HfApi
    # 1. SFT 合并模型
    merged = os.path.join(ROOT, "..", "models", "qwen2.5_0.5b_roleplay_merged")
    merged = os.path.abspath(merged)
    if os.path.exists(os.path.join(merged, "model.safetensors")):
        print(f"[INFO] 使用 SFT 合并模型（Base + LoRA 合并，float32）: {merged}")
        return merged
    # 2. Base 模型
    base_dir = os.path.expanduser("~") + r"\.cache\huggingface\hub"
    for name in ["models--Qwen--Qwen2.5-0.5B-Base", "models--Qwen--Qwen2.5-0.5B-Instruct"]:
        cand = os.path.join(base_dir, name, "snapshots")
        if os.path.exists(cand):
            snaps = os.listdir(cand)
            if snaps:
                print(f"[INFO] 使用模型: {name}")
                return os.path.join(cand, snaps[0])
    return "Qwen/Qwen2.5-0.5B-Instruct"

MODEL_PATH = find_base_model()

args = dict(
    stage="dpo",
    do_train=True,
    model_name_or_path=MODEL_PATH,
    template="qwen",
    finetuning_type="lora",
    lora_target="all",
    lora_rank=8,
    dataset_dir=DATA_DIR,
    dataset="judicial_dpo_data",
    pref_beta=0.1,
    learning_rate=5.0e-6,
    num_train_epochs=2.0,
    per_device_train_batch_size=1,
    cutoff_len=512,
    output_dir=OUTPUT_DIR,
    logging_steps=1,
    plot_loss=True,
    overwrite_output_dir=True,
    bf16=False,
    fp16=False,
    use_cpu=True,
    seed=42,
    report_to="none",
)

print("=" * 60)
print("实验04 DPO 偏好对齐训练")
print(f"基座: {MODEL_PATH}")
print(f"数据: {DATA_DIR}/judicial_dpo_data (30 对)")
print(f"超参: beta={args['pref_beta']}, lr={args['learning_rate']}, epochs={args['num_train_epochs']}")
print(f"输出: {OUTPUT_DIR}")
print("=" * 60)

with open(os.path.join(OUTPUT_DIR, "train_config.json"), "w", encoding="utf-8") as f:
    json.dump(args, f, ensure_ascii=False, indent=2)

from llamafactory.train.tuner import run_exp
result = run_exp(args)

print("\n训练完成:", result)
print("输出目录文件:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    size = os.path.getsize(os.path.join(OUTPUT_DIR,f))
    print(f"  {f} ({size}B)")

