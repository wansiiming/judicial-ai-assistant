#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实验三 司法文书四字段抽取（精简提交版）

流程：数据质检 -> LoRA SFT 训练 -> 贪心解码评估 -> 基座 vs SFT 对照

用法：
    python lab_03_sft_submit.py check                          # 数据质检
    python lab_03_sft_submit.py train                          # LoRA SFT 训练
    python lab_03_sft_submit.py eval --model base --split dev  # 评基座（开发集）
    python lab_03_sft_submit.py eval --model sft  --split dev  # 评微调（开发集）
    python lab_03_sft_submit.py eval --model sft  --split test # 封存集验收
    python lab_03_sft_submit.py compare                        # BASE vs SFT 对照表

目录约定：
    data/lab03/{train,dev,test}.json   语料 30/10/10（字段 instruction/input/output）
    output/lab03/                      训练产物（adapter + training_loss.png + train_results.json）
    runs/lab03/                        评估结果（eval_{split}_{model}.json）

判分口径：
    · 输出必须是且仅是 {原告, 被告, 案由, 涉案金额} 四键 JSON；整段解析失败则四字段全错
    · 金额折算成元后数值相等才算对；参考为 null 时预测也必须是 null（否则记无依据补全）
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data", "lab03")
OUT_DIR = os.path.join(ROOT, "output", "lab03")
RUN_DIR = os.path.join(ROOT, "runs", "lab03")
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

FIELDS = ["原告", "被告", "案由", "涉案金额"]
UNIT = {"万元": 10000, "元": 1}

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def model_path():
    """优先离线使用本地缓存，未命中再联网下载。"""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(MODEL_ID, local_files_only=True)
    except Exception:
        return snapshot_download(MODEL_ID)


def build_prompt(tokenizer, item):
    """训练与评估保持同一拼法：instruction + 换行 + input，走 Qwen 聊天模板。"""
    user = item["instruction"] + "\n" + item["input"]
    return tokenizer.apply_chat_template([{"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True)


# ------------------------------------------------------------------ 判分
def parse_amount(value):
    """'35万元' -> 350000.0；无法解析返回 None。"""
    if value is None:
        return None
    m = re.match(r"^(\d[\d,]*(?:\.\d+)?)(万元|元)$", str(value).replace(" ", "").strip())
    return float(m.group(1).replace(",", "")) * UNIT[m.group(2)] if m else None


def judge_one(pred_text, ref):
    """返回 (逐字段对错 dict, json 是否合格, 是否无依据补全)。"""
    try:
        pred = json.loads(pred_text)
        json_ok = isinstance(pred, dict) and set(pred) == set(FIELDS)
    except Exception:
        json_ok, pred = False, {}
    if not json_ok:  # 整段解析失败：四字段全错
        return {k: False for k in FIELDS}, False, False

    hits = {k: isinstance(pred.get(k), str) and pred[k].strip() == ref[k].strip()
            for k in ("原告", "被告", "案由")}
    got = pred.get("涉案金额")
    if ref["涉案金额"] is None:
        hits["涉案金额"] = got is None
        fabricated = got is not None          # 参考为 null 却给出数值 = 无依据补全
    else:
        fabricated = False
        p, r = parse_amount(got), parse_amount(ref["涉案金额"])
        hits["涉案金额"] = p is not None and p == r
    return hits, True, fabricated


def aggregate(rows):
    """汇总指导书指标 ①~④，附原始计数；分母为 0 标注不适用。"""
    total = len(rows)
    json_ok = sum(r["json_ok"] for r in rows)
    perfect = sum(1 for r in rows if r["json_ok"] and all(r["hits"].values()))
    field_hits = {k: sum(r["hits"][k] for r in rows) for k in FIELDS}

    amount_rows = [r for r in rows if r["ref"]["涉案金额"] is not None]
    null_rows = [r for r in rows if r["ref"]["涉案金额"] is None]

    by_type = {}
    for r in rows:
        s = by_type.setdefault(r["type"], [0, 0])
        s[0] += sum(r["hits"].values())
        s[1] += len(FIELDS)

    return {
        "json_ok": f"{json_ok}/{total}",
        "perfect_rate": f"{perfect}/{total}",                          # ① 文书完全正确率
        "field_hits_total": f"{sum(field_hits.values())}/{total * 4}", #    字段合计
        "field_detail": {k: f"{v}/{total}" for k, v in field_hits.items()},
        "amount_rate": (f"{sum(r['hits']['涉案金额'] for r in amount_rows)}/{len(amount_rows)}"
                        if amount_rows else "不适用"),                  # ② 金额准确率
        "null_keep_rate": (f"{sum(1 for r in null_rows if r['hits']['涉案金额'] and r['json_ok'])}/{len(null_rows)}"
                           if null_rows else "不适用"),                 # ③ 缺失值保留率
        "by_type": {t: f"{h}/{n}" for t, (h, n) in sorted(by_type.items())},  # ④ 分题型
        "fabricated": sum(r["fabricated"] for r in rows),
    }


# ------------------------------------------------------------------ 数据质检
def stage_check():
    problems = []
    ids = {}
    for split in ("train", "dev", "test"):
        rows = load_json(os.path.join(DATA_DIR, f"{split}.json"))
        ids[split] = [r["case_id"] for r in rows]
        for r in rows:
            try:
                ref = json.loads(r["output"])
            except Exception:
                problems.append(f"{r['case_id']}: output 非法 JSON")
                continue
            if list(ref) != FIELDS:
                problems.append(f"{r['case_id']}: 键集合或键序不符")
            amt = ref["涉案金额"]
            if amt is not None and amt not in r["input"]:
                problems.append(f"{r['case_id']}: 金额 {amt} 不在正文中")
        print(f"[{split}] {len(rows)} 条")
    overlap = set(ids["train"]) & set(ids["dev"]) | set(ids["train"]) & set(ids["test"]) | set(ids["dev"]) & set(ids["test"])
    if overlap:
        problems.append(f"案件隔离失败: {overlap}")
    print("案件隔离:", "通过（三集合 case_id 无交集）" if not overlap else f"失败 {overlap}")
    print(f"问题数: {len(problems)}")
    for p in problems:
        print("  -", p)
    return 0 if not problems else 1


# ------------------------------------------------------------------ 训练
def stage_train():
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(model_path())
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path(), dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                            target_modules="all-linear", task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"可训练参数 {trainable:,} / {total:,} = {trainable / total:.2%}")

    # 标签掩码：prompt 段置 -100，只对回答段计算损失；cutoff_len=512
    feats = []
    for row in load_json(os.path.join(DATA_DIR, "train.json")):
        p_ids = tokenizer(build_prompt(tokenizer, row), add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(row["output"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[:512]
        feats.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                      "labels": ([-100] * len(p_ids) + a_ids)[:512]})

    def collate(batch):
        width = max(len(x["input_ids"]) for x in batch)
        pad = tokenizer.pad_token_id
        tensor = lambda v: torch.tensor(v, dtype=torch.long)
        return {"input_ids": tensor([x["input_ids"] + [pad] * (width - len(x["input_ids"])) for x in batch]),
                "attention_mask": tensor([x["attention_mask"] + [0] * (width - len(x["input_ids"])) for x in batch]),
                "labels": tensor([x["labels"] + [-100] * (width - len(x["input_ids"])) for x in batch])}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=OUT_DIR, per_device_train_batch_size=1, gradient_accumulation_steps=2,
            learning_rate=1e-4, num_train_epochs=2.0, logging_steps=1,
            save_strategy="no", report_to=[], fp16=False, seed=42,
            use_cpu=not torch.cuda.is_available(), remove_unused_columns=False),
        train_dataset=Dataset.from_list(feats), data_collator=collate)
    trainer.train()
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    save_json(os.path.join(OUT_DIR, "train_results.json"),
              {"train_loss": losses[-1], "epoch": trainer.state.epoch, "steps": trainer.state.global_step,
               "train_runtime": trainer.state.log_history[-1].get("train_runtime", 0.0),
               "loss_curve": losses})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.plot(range(1, len(losses) + 1), losses, linewidth=1.2)
    plt.xlabel("logging step"); plt.ylabel("loss"); plt.title("LoRA SFT loss"); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "training_loss.png"), dpi=150); plt.close()
    print(f"训练完成：train_loss={losses[-1]:.4f}  steps={trainer.state.global_step}  产物 -> {OUT_DIR}")
    return 0


# ------------------------------------------------------------------ 评估
def stage_eval(model_kind, split):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = OUT_DIR if model_kind == "sft" else None
    tokenizer = AutoTokenizer.from_pretrained(model_path())
    model = AutoModelForCausalLM.from_pretrained(model_path(), dtype=torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")

    rows = load_json(os.path.join(DATA_DIR, f"{split}.json"))
    results = []
    for i, item in enumerate(rows, 1):
        inputs = tokenizer(build_prompt(tokenizer, item), return_tensors="pt")["input_ids"].to(model.device)
        with torch.no_grad():  # 贪心解码，保证可复现
            out = model.generate(inputs, do_sample=False, max_new_tokens=200,
                                 pad_token_id=tokenizer.eos_token_id,
                                 attention_mask=torch.ones_like(inputs))
        answer = tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True).strip()
        ref = json.loads(item["output"])
        hits, json_ok, fabricated = judge_one(answer, ref)
        results.append({"case_id": item["case_id"], "type": item["type"], "answer": answer,
                        "ref": ref, "hits": hits, "json_ok": json_ok, "fabricated": fabricated})
        print(f"  {i:2d} {item['case_id']} [{item['type']}] 字段 {sum(hits.values())}/4 "
              f"{'JSON-OK' if json_ok else 'JSON-FAIL'}")

    agg = aggregate(results)
    save_json(os.path.join(RUN_DIR, f"eval_{split}_{model_kind}.json"),
              {"model": model_kind, "split": split,
               "decoding": {"do_sample": False, "max_new_tokens": 200, "dtype": "float32"},
               "metrics": agg, "items": results})
    print(f"\n① 文书完全正确率 : {agg['perfect_rate']}   (JSON 合格 {agg['json_ok']})")
    print(f"   字段合计      : {agg['field_hits_total']}   逐项 {agg['field_detail']}")
    print(f"② 金额准确率    : {agg['amount_rate']}")
    print(f"③ 缺失值保留率  : {agg['null_keep_rate']}")
    print(f"④ 分题型        : {agg['by_type']}")
    print(f"   无依据补全    : {agg['fabricated']}")
    return 0


# ------------------------------------------------------------------ 对照
def stage_compare():
    base = load_json(os.path.join(RUN_DIR, "eval_dev_base.json"))["metrics"]
    sft = load_json(os.path.join(RUN_DIR, "eval_dev_sft.json"))["metrics"]
    print(f"{'指标':<18}{'BASE':>12}{'SFT':>12}")
    for key, label in (("perfect_rate", "① 文书完全正确率"), ("field_hits_total", "   字段合计"),
                       ("amount_rate", "② 金额准确率"), ("null_keep_rate", "③ 缺失保留率"),
                       ("fabricated", "   无依据补全")):
        print(f"{label:<18}{str(base[key]):>12}{str(sft[key]):>12}")
    print("④ 分题型字段准确率")
    for t in sorted(set(base["by_type"]) | set(sft["by_type"])):
        print(f"  {t:<10} BASE {base['by_type'].get(t, '-'):>8}   SFT {sft['by_type'].get(t, '-'):>8}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="实验三 司法文书四字段抽取（精简提交版）")
    parser.add_argument("stage", choices=["check", "train", "eval", "compare"])
    parser.add_argument("--model", choices=["base", "sft"], default="sft")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    cli = parser.parse_args()
    if cli.stage == "check":
        return stage_check()
    if cli.stage == "train":
        return stage_train()
    if cli.stage == "eval":
        return stage_eval(cli.model, cli.split)
    return stage_compare()


if __name__ == "__main__":
    sys.exit(main())
