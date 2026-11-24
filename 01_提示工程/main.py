# ====================================================================
# 实验一：裁判文书提示工程与要素提取 (main.py)
# 学生：王子鸣  学号：249990431  班级：智科3班
# 主题：与公司有关的纠纷
# 模型：Qwen2.5-0.5B-Instruct (本地 CPU 推理)
# ====================================================================
# 功能：一个文件跑通全流程
#   1. 加载脱敏数据集 data/court_judgements.json
#   2. 两套提示词模板：Zero-Shot 与 Few-Shot+CoT
#   3. 用 HuggingFaceLLM 加载 Qwen2.5-0.5B-Instruct
#   4. 批量推理 50 份文书，输出 JSON 提取结果
#   5. 支持 4 组实验：ZS_T01 / ZS_T15 / FS_T01 / FS_T15
# 提取字段：plaintiff(原告)、defendant(被告)、cause(案由)、amount(涉案金额)、verdict(判决结果)
# ====================================================================
# 用法：
#   python main.py test     # 只跑 2 份 × 2 模板（ZS_T01 + FS_T01）做测试
#   python main.py full     # 跑全量 50 份 × 4 组（ZS_T01/ZS_T15/FS_T01/FS_T15）
# ====================================================================

import sys
import os
import json
import time
from pathlib import Path

# 强制离线模式，避免 transformers/huggingface_hub 联网检查本地模型
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from llama_index.core import PromptTemplate
from llama_index.llms.huggingface import HuggingFaceLLM


# ====================================================================
# 1. 提示词模板设计
# ====================================================================

# ---------- 模板 A：Zero-Shot ----------
# 直接下达指令，不给示例，依赖模型自身理解
ZERO_SHOT_TEMPLATE = PromptTemplate(
    "你是一名法律文书分析助手。请从下面的裁判文书中提取关键要素，"
    "只输出 JSON 格式结果，不要输出其他内容。\n"
    "需要提取的字段：\n"
    "- plaintiff：原告姓名或名称\n"
    "- defendant：被告姓名或名称\n"
    "- cause：案由（如侵害发明专利权纠纷）\n"
    "- amount：涉案金额（元），无则填 null\n"
    "- verdict：判决结果（一句话概括）\n\n"
    "裁判文书：\n{text}\n\n"
    "JSON 输出："
)

# ---------- 模板 B：Few-Shot + CoT ----------
# 给出 2 个输入-输出示范样例 + 思维链引导分步推理
FEW_SHOT_COT_TEMPLATE = PromptTemplate(
    "你是法律文书分析助手。请参考下面示例，从裁判文书中提取5个字段，"
    "并严格按 JSON 格式输出，不要输出 JSON 以外的内容。\n"
    "字段：plaintiff(原告)、defendant(被告)、cause(案由)、amount(涉案金额)、verdict(判决结果)\n\n"
    "【示例1】\n"
    "文书：上诉人某甲公司因与被上诉人某乙公司侵害发明专利权纠纷一案，不服一审判决。"
    "判决如下：驳回上诉，维持原判。一审案件受理费10000元。\n"
    "思考：原告某乙公司，被告某甲公司；案由侵害发明专利权纠纷；金额10000元；判决驳回上诉维持原判。\n"
    "输出：{{\"plaintiff\":\"某乙公司\",\"defendant\":\"某甲公司\",\"cause\":\"侵害发明专利权纠纷\",\"amount\":10000,\"verdict\":\"驳回上诉，维持原判\"}}\n\n"
    "【示例2】\n"
    "文书：原告某丙公司与被告某丁公司植物新品种权权属纠纷。判决：确认品种权归原告。案件受理费5000元。\n"
    "思考：原告某丙公司，被告某丁公司；案由植物新品种权权属纠纷；金额5000元；判决确认品种权归原告。\n"
    "输出：{{\"plaintiff\":\"某丙公司\",\"defendant\":\"某丁公司\",\"cause\":\"植物新品种权权属纠纷\",\"amount\":5000,\"verdict\":\"确认品种权归原告\"}}\n\n"
    "【请提取】\n"
    "文书：{text}\n"
    "思考："
)


# ====================================================================
# 2. 模型加载
# ====================================================================
def load_llm(temperature=0.1, max_new_tokens=512):
    """加载 Qwen2.5-0.5B-Instruct 本地模型"""
    print(f"[加载模型] Qwen2.5-0.5B-Instruct | temperature={temperature} | device=cpu")
    llm = HuggingFaceLLM(
        model_name="./Qwen2.5-0.5B-Instruct",
        tokenizer_name="./Qwen2.5-0.5B-Instruct",
        max_new_tokens=max_new_tokens,
        generate_kwargs={
            "temperature": temperature,
            "top_p": 0.9,
            "repetition_penalty": 1.1,
            "do_sample": True if temperature > 1.0 else False,
        },
        device_map="cpu",
    )
    print("[加载模型] 成功！")
    return llm


# ====================================================================
# 3. JSON 容错解析
# ====================================================================
def parse_json_from_output(raw, template_name):
    """从模型输出中提取 JSON"""
    import re
    # 尝试直接解析
    try:
        return json.loads(raw)
    except Exception:
        pass
    # 尝试提取输出后的 {...}
    m = re.search(r"输出[：:]\s*(\{.*?\})", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # 尝试提取最后一个 {...} 块（避免思考过程中的片段）
    matches = re.findall(r"\{[^{}]*\}", raw, re.DOTALL)
    for m_str in reversed(matches):
        try:
            return json.loads(m_str)
        except Exception:
            pass
    # 尝试宽松解析：修复常见错误（单引号→双引号）
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        candidate = m.group(0).replace("'", '"')
        try:
            return json.loads(candidate)
        except Exception:
            pass
    return None


# ====================================================================
# 4. 批量推理
# ====================================================================
def run_extraction(llm, template, template_name, data, temperature, max_n=50):
    """对 50 份文书批量推理，输出 JSON 结果"""
    results = []
    total = min(max_n, len(data))
    print(f"\n{'='*70}")
    print(f"[开始推理] 模板={template_name} | temperature={temperature} | 文书数={total}")
    print(f"{'='*70}")

    t_start = time.time()
    for i, item in enumerate(data[:total]):
        text = item.get("desensitized_text", "")[:1500]  # 截断防超长
        case_number = item.get("case_number", f"未知{i}")
        t1 = time.time()

        try:
            # 渲染模板
            prompt = template.format(text=text)
            # 模型推理
            raw_output = llm.complete(prompt).text.strip()
            elapsed = time.time() - t1

            # 尝试解析 JSON
            json_result = parse_json_from_output(raw_output, template_name)

            result = {
                "case_number": case_number,
                "template": template_name,
                "temperature": temperature,
                "raw_output": raw_output[:500],
                "parsed": json_result,
                "elapsed_sec": round(elapsed, 2),
                "status": "success" if json_result else "parse_fail",
            }
        except Exception as e:
            elapsed = time.time() - t1
            result = {
                "case_number": case_number,
                "template": template_name,
                "temperature": temperature,
                "raw_output": f"ERROR: {e}",
                "parsed": None,
                "elapsed_sec": round(elapsed, 2),
                "status": "error",
            }

        results.append(result)
        # 进度输出
        status_mark = "OK" if result["status"] == "success" else "FAIL"
        print(f"[{i+1:02d}/{total}] {case_number} | {status_mark} | {elapsed:.1f}s | parsed={json_result is not None}")

    total_time = time.time() - t_start
    success_count = sum(1 for r in results if r["status"] == "success")
    print(f"\n[完成] 成功 {success_count}/{total} | 总耗时 {total_time:.1f}s | 平均 {total_time/total:.1f}s/份")
    return results


# ====================================================================
# 5. 对比分析
# ====================================================================
REQUIRED_FIELDS = ["plaintiff", "defendant", "cause", "amount", "verdict"]


def analyze_group(file_path):
    """分析单组结果：字段完整率"""
    if not os.path.exists(file_path):
        return None
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    total = len(data)
    if total == 0:
        return None
    success = sum(1 for r in data if r["status"] == "success")
    field_complete = 0
    field_counts = {f: 0 for f in REQUIRED_FIELDS}
    for r in data:
        parsed = r.get("parsed")
        if parsed and isinstance(parsed, dict):
            all_present = True
            for f in REQUIRED_FIELDS:
                if f in parsed and parsed[f]:
                    field_counts[f] += 1
                else:
                    all_present = False
            if all_present:
                field_complete += 1
    return {
        "total": total,
        "success": success,
        "success_rate": success / total * 100 if total else 0,
        "field_complete": field_complete,
        "field_complete_rate": field_complete / total * 100,
        "field_counts": field_counts,
        "avg_time": sum(r.get("elapsed_sec", 0) for r in data) / total,
    }


def print_comparison(stats):
    """打印对比表"""
    print("\n" + "=" * 70)
    print("对比分析")
    print("=" * 70)

    zs = stats.get("ZS_T01")
    fs = stats.get("FS_T01")

    # 表1：模板对比
    print("\n[表1] Zero-Shot vs Few-Shot+CoT (temperature=0.1)")
    print(f"{'指标':<20}{'Zero-Shot':<20}{'Few-Shot+CoT':<20}")
    print("-" * 60)
    if zs and fs:
        print(f"{'JSON解析成功率':<18}{zs['success']}/{zs['total']} ({zs['success_rate']:.1f}%)      {fs['success']}/{fs['total']} ({fs['success_rate']:.1f}%)")
        print(f"{'字段完整率':<18}{zs['field_complete']}/{zs['total']} ({zs['field_complete_rate']:.1f}%)      {fs['field_complete']}/{fs['total']} ({fs['field_complete_rate']:.1f}%)")
        print(f"{'平均耗时':<18}{zs['avg_time']:.1f}s/份{'':<10}{fs['avg_time']:.1f}s/份")
        for f in REQUIRED_FIELDS:
            print(f"  {f+'字段':<16}{zs['field_counts'][f]}/{zs['total']:<12}{fs['field_counts'][f]}/{fs['total']}")

    # 表2：温度对比
    zs15 = stats.get("ZS_T15")
    fs15 = stats.get("FS_T15")
    print("\n[表2] temperature=0.1 vs 1.5")
    print(f"{'模板':<15}{'指标':<15}{'T=0.1':<20}{'T=1.5':<20}")
    print("-" * 70)
    if zs and zs15:
        print(f"{'Zero-Shot':<13}{'成功率':<13}{zs['success_rate']:.1f}%{'':<12}{zs15['success_rate']:.1f}%")
        print(f"{'Zero-Shot':<13}{'完整率':<13}{zs['field_complete_rate']:.1f}%{'':<12}{zs15['field_complete_rate']:.1f}%")
    if fs and fs15:
        print(f"{'Few-Shot':<13}{'成功率':<13}{fs['success_rate']:.1f}%{'':<12}{fs15['success_rate']:.1f}%")
        print(f"{'Few-Shot':<13}{'完整率':<13}{fs['field_complete_rate']:.1f}%{'':<12}{fs15['field_complete_rate']:.1f}%")

    # 结论
    print("\n[结论]")
    if zs and fs:
        if fs["success_rate"] >= zs["success_rate"]:
            print("- Few-Shot+CoT 模板的 JSON 解析成功率优于或等于 Zero-Shot，示范样例有效约束了输出格式。")
        else:
            print("- Zero-Shot 模板的 JSON 解析成功率更高，Few-Shot+CoT 模板过长可能影响小模型注意力。")
        if fs["field_complete_rate"] >= zs["field_complete_rate"]:
            print("- Few-Shot+CoT 在字段完整率上更优，CoT 思维链有助于分步提取各字段。")
        else:
            print("- Zero-Shot 在字段完整率上略优。")
    if zs and zs15:
        if zs["success_rate"] >= zs15["success_rate"]:
            print("- temperature=0.1 比 1.5 更稳定，低温度减少随机性，JSON格式更规范。")

    print("\n" + "=" * 70)


# ====================================================================
# 6. 主流程
# ====================================================================
def main():
    # 实验模式选择
    # "test" = 只跑 2 份测试；"full" = 跑全量 50 份 × 4 组
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"

    print("=" * 70)
    print("实验一：裁判文书提示工程与要素提取 - LLM 推理")
    print("学生：王子鸣 | 学号：249990431 | 班级：智科3班")
    print("主题：与公司有关的纠纷")
    print(f"模式：{mode}")
    print("=" * 70)

    # 1. 加载数据集
    data_path = Path("./data/court_judgements.json")
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[数据集] 加载 {len(data)} 份文书")

    # 测试模式：只跑 2 份 × 2 模板
    if mode == "test":
        max_n = 2
        groups = [
            ("ZS_T01", ZERO_SHOT_TEMPLATE, "Zero-Shot", 0.1),
            ("FS_T01", FEW_SHOT_COT_TEMPLATE, "Few-Shot+CoT", 0.1),
        ]
    elif mode == "full":
        # 全量模式：50 份 × 4 组
        max_n = 50
        groups = [
            ("ZS_T01", ZERO_SHOT_TEMPLATE, "Zero-Shot", 0.1),
            ("ZS_T15", ZERO_SHOT_TEMPLATE, "Zero-Shot", 1.5),
            ("FS_T01", FEW_SHOT_COT_TEMPLATE, "Few-Shot+CoT", 0.1),
            ("FS_T15", FEW_SHOT_COT_TEMPLATE, "Few-Shot+CoT", 1.5),
        ]
    else:
        print(f"[错误] 未知模式：{mode}，请使用 test 或 full")
        return

    # 输出目录
    out_dir = Path("./results")
    out_dir.mkdir(exist_ok=True)

    # 2. 每组实验
    for group_name, template, template_label, temp in groups:
        print(f"\n{'#'*70}")
        print(f"# 实验组：{group_name} | 模板={template_label} | T={temp}")
        print(f"{'#'*70}")

        # 每组独立加载模型（参数不同）
        llm = load_llm(temperature=temp, max_new_tokens=512)

        # 批量推理
        results = run_extraction(llm, template, template_label, data, temp, max_n=max_n)

        # 保存结果
        out_file = out_dir / f"{group_name}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"[保存] {out_file}")

        # 释放模型
        del llm
        import gc
        gc.collect()

    # 3. 对比分析（仅 full 模式）
    if mode == "full":
        stats = {}
        for group_name, _, _, _ in groups:
            stats[group_name] = analyze_group(f"results/{group_name}.json")
            s = stats[group_name]
            if s:
                print(f"[{group_name}] 成功 {s['success']}/{s['total']} | 字段完整率 {s['field_complete_rate']:.1f}% | 平均 {s['avg_time']:.1f}s/份")

        print_comparison(stats)

        # 保存统计
        with open("results/stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print("[保存] results/stats.json")

    print("\n" + "=" * 70)
    print("全部实验组完成！结果保存在 ./results/ 目录")
    print("=" * 70)


if __name__ == "__main__":
    main()
