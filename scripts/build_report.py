"""Build the Chinese course report and the README result table from experiment artifacts."""

from importlib.metadata import version
from pathlib import Path
import platform
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_common import MARKDOWN, student_meta
from src.data.dataset_io import read_json
from src.data.prepare_data import write_json


OUTPUTS = ROOT / "outputs"
SUBSETS = {"standard": "标准改写", "colloquial": "口语改写", "typo": "错别字", "ood": "域外查询"}
METHODS = {"M0": "词法基线", "M1": "BiLSTM-Attention", "M2": "基础双塔", "M3": "难负样本双塔",
           "M4a": "交叉编码，无 R-Drop", "M4b": "交叉编码，含 R-Drop"}
SCORE_KEYS = ("recall_at_1", "recall_at_3", "recall_at_5", "mrr_at_5", "ndcg_at_5")


def load(name):
    return read_json(OUTPUTS / f"{name}.json")


def f(value, digits=4):
    return f"{value:.{digits}f}"


def pct(value, digits=2):
    return f"{value * 100:.{digits}f}%"


def pp(value):
    return f"{value * 100:.2f}"


def table(headers, rows):
    def row(values):
        return "| " + " | ".join(str(value).replace("|", "／").replace("\n", " ") for value in values) + " |"
    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(values) for values in rows)])


def figure(file, title, source):
    return f"![{title}](../figures/{file}.png)\n\n{title}。数据或实现来源见 {source}。"


def paragraph(*pieces):
    return "\n\n".join(piece.strip() for piece in pieces)


def environment_record(m1):
    if not torch.cuda.is_available():
        raise RuntimeError("Run report build in a CUDA-enabled Python environment matching the recorded experiments")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name != m1["gpu_name"] or str(torch.__version__) != m1["torch_version"]:
        raise ValueError("report runtime does not match the recorded M1 GPU and PyTorch")
    record = {
        "python": platform.python_version(), "windows": platform.release(),
        "gpu": gpu.name, "vram_bytes": gpu.total_memory,
        "torch": m1["torch_version"], "cuda": m1["cuda_version"],
        "packages": {item: version(item) for item in
                     ("transformers", "datasets", "scikit-learn", "rank-bm25", "jieba", "fastapi",
                      "onnx", "onnxruntime", "reportlab", "PyMuPDF")},
    }
    write_json(OUTPUTS / "report_environment.json", record)
    return load("report_environment")


def leaderboard(final, concise=False):
    rows = []
    for result in final["models"]:
        ranking = result["ranking"]["overall"]
        latency = result["latency_ms"]
        model = result["label"]
        if concise:
            rows.append((model, *(f(ranking[key]) for key in SCORE_KEYS), f(latency["p95_ms"], 2)))
        else:
            rows.append((model, *(f(ranking[key]) for key in SCORE_KEYS), f(latency["p50_ms"], 2),
                         f(latency["p95_ms"], 2)))
    tail = ("P95/ms",) if concise else ("P50/ms", "P95/ms")
    return table(("模型", "R@1", "R@3", "R@5", "MRR@5", "NDCG@5", *tail), rows)


def dataset_page(data):
    af, ec = data["afqmc"], data["ecom_faq"]
    removed, split_counts = af["removed_from_official_train"], af["split_counts"]
    faq, test = ec["counts"], ec["split_subset_counts"]["test"]
    return paragraph(
        "## 二、数据集、清洗与防泄漏",
        f"公开基准采用 [{af['dataset_id']}](https://huggingface.co/datasets/{af['dataset_id']}/tree/{af['revision']})。"
        "该快照的数据卡标注 Apache-2.0，AFQMC 属于 CLUE 的中文金融句对匹配任务。"
        "通过 Hugging Face datasets 读取官方 JSON，官方开发集整组保留为最终测试集。",
        table(("划分或处理", "句对数量"), (
            ("官方训练集原始", f"{af['raw_counts']['train']:,}"),
            ("剔除重复 / 标签冲突 / 留出集复现",
             f"{removed['duplicate']} / {removed['conflicting_labels']} / {removed['held_out_pair']}"),
            ("清洗后训练池", f"{af['official_train_after_dedup_and_holdout_filter']:,}"),
            ("训练 / 验证 / 官方开发集测试", " / ".join(f"{split_counts[key]:,}" for key in ("train", "val", "test"))),
        )),
        f"电商知识库共 {faq['kb']} 条标准问答，覆盖 " +
        "、".join(f"{category}（{count}）" for category, count in ec["kb_category_counts"].items()) + "。"
        f"由独立编写的口语正例与同类、跨类负例组成 {faq['train_pairs']:,} 对训练样本。"
        f"验证集含 {ec['split_subset_counts']['val']['standard']} 条域内和 "
        f"{ec['split_subset_counts']['val']['ood']} 条域外查询。测试集的标准改写、口语改写、同音或错别字扰动、"
        "域外主题分别为 " + "、".join(f"{test[key]} 条" for key in SUBSETS) + "。"
        "电商问法和答案基于常见业务流程编写，语料来源为项目自建样例。",
        "预处理统一全半角、去除零宽和控制字符、压缩空白与重复标点，"
        "用正则替换订单号、手机号、金额和快递单号。AFQMC 按归一化无序句对去重，"
        f"用种子 {af['seed']} 按标签分层划分训练与验证。"
        f"AFQMC 的三对划分交集为 {list(af['pair_overlap'].values())}；"
        "电商侧同时检查训练对的两个文本字段、验证集、测试集及知识库标准问，"
        f"六对集合的归一化文本交集为 {list(ec['text_overlap'].values())}。",
        figure("fig2_dataset_distribution", "图 2  电商数据构成与测试文本长度", "data_stats.json 和 wp4_length_histograms.json"),
    )


def methods_page(runs, m0, calibration):
    m2, m3, m4b = (runs[key] for key in ("M2", "M3", "M4b"))
    return paragraph(
        "### 3.2 评分模块与自主实现范围",
        f"**M0 词法基线。** jieba 词分词用于 BM25，字符一元组、二元组用于 TF-IDF 余弦。"
        f"验证网格选择 BM25 权重 {f(m0['alpha'], 2)}，正式测试由字符 TF-IDF 给分；AFQMC 在训练语料拟合统计量，验证集选择阈值。",
        " **M1 孪生网络。** 共享字符嵌入维度 128，空间 Dropout 后进入两层双向 LSTM，每个方向隐藏维度 128。"
        "自实现带掩码的加性注意力对时间维加权汇聚为 256 维。将双句向量、绝对差与逐元素积拼接成 1024 维，"
        "通过 LayerNorm 和 GELU MLP 得到匹配 logit。FAQ 用归一化句向量排序，AFQMC 用匹配头。",
        f"**M2/M3 双塔。** 共用 {m2['backbone']} 编码器，顶层序列向量经掩码均值池化及 L2 归一化。"
        "M2 的可学习缩放与偏置将余弦变成 BCE logit。M3 保留 BCE，加入 AFQMC 批内 InfoNCE 和有显式难负样本的 FAQ InfoNCE，"
        "对候选去重并用 FAQ 标识屏蔽假负例。难负样本由 BM25 和 M2 排名经倒数排名融合获得。",
        f"**M4a/M4b 交叉编码。** 输入为 [CLS] 查询 [SEP] 候选 [SEP]，上限 {m4b['max_length']} token。"
        "分类头融合首位与掩码均值向量，经过 LayerNorm、Dropout 和线性层输出两个 logit。"
        f"M4b 分别走两条独立 Dropout 路径，将平均交叉熵与系数 {f(m4b['rdrop_alpha'], 1)} 的双向平均 KL 相加。"
        "冻结前缀可在两条路径间复用。",
        f"**M5 级联。** 默认召回 {calibration['top_k']} 条候选，令 s 为交叉模型两类 logit 的差，"
        "融合分 = λ × sigmoid(s/T) + (1−λ) × clip(余弦, 0, 1)。"
        "验证集上的温度和阈值共同约束排序置信度与直答、澄清、域外拒识三类输出。",
        table(("模块", "项目直接实现与外部依赖"), (
            ("清洗、划分、评测与业务界面", "项目实现脱敏、去重、数据切分、混淆统计和路由。指标复用 scikit-learn 基础函数；页面使用原生 HTML/CSS/JS 和 FastAPI。"),
            ("M0 词法基线", "复用 rank-bm25、jieba、scikit-learn 分词向量化等接口；项目实现两路归一化、融合和验证选参。"),
            ("M1 模型与训练", "以 PyTorch 基础层实现孪生结构、掩码注意力、交互头、联合训练和检查点选择；从随机权重训练。"),
            ("M2/M3/M4b 模型", f"Transformers 加载外部 {m3['backbone']} 权重；项目实现池化、匹配头、对比目标、挖掘、R-Drop 及训练流程。"),
            ("M5 推理与报告", "项目实现检索、精排融合、温度拟合、拒识和导出适配；推理复用 PyTorch/ONNX Runtime，报告使用 ReportLab 与 PyMuPDF。"),
        )),
    )


def settings_page(environment, runs, final):
    hardware = table(("项目", "实测配置"), (
        ("操作系统 / Python", f"Windows {environment['windows']} / Python {environment['python']}"),
        ("GPU / 显存", f"{environment['gpu']} / {environment['vram_bytes'] / 2**30:.2f} GiB"),
        ("PyTorch / CUDA", f"{environment['torch']} / {environment['cuda']}"),
        ("Transformers / ONNX Runtime", f"{environment['packages']['transformers']} / {environment['packages']['onnxruntime']}"),
    ))
    settings = []
    for name, config in runs.items():
        if name == "M0":
            settings.append((name, "CPU", "—", "—", "—", "—", 0, "—"))
            continue
        lr = config.get("init_lr", config.get("lr"))
        length = config.get("max_len", config.get("max_length"))
        settings.append((name, config["device"], f"{lr:.1e}", config["batch_size"], length,
                         f"{config['epochs']} / {config['best_epoch']}", f"{config['num_params']:,}",
                         f(config["train_time_sec"], 1)))
    cascade = next(row for row in final["models"] if row["mode"] == "m5_cascade_pt")
    return paragraph(
        "## 四、实验设置与评价指标",
        hardware,
        table(("训练模型", "设备", "初始 LR", "Batch", "长度上限", "轮次/最佳", "参数量", "训练/s"), settings),
        f"训练模型使用种子 {runs['M1']['seed']} 和 FP16 AMP。M1 使用 AdamW、余弦退火与梯度裁剪，"
        "M2–M4 使用 AdamW、线性预热与余弦衰减。M2–M4 从同一版本骨干独立初始化，"
        f"冻结底部编码层并微调顶部 {runs['M2']['trainable_transformer_layers']} 层和任务参数。"
        f"M5 复用 M3 与 M4b 检查点，共 {cascade['num_params']:,} 个参数，只拟合验证参数。",
        "### 4.1 二分类、排序、拒识与延迟",
        "- **Accuracy** 为正确分类数除以样本数。每类 F1 = 2PR/(P+R)，**Macro-F1** 对正负两类 F1 取算术平均。\n"
        "- **Recall@K** 是真实 FAQ 出现在前 K 位的域内查询占比。**MRR@5** 对前五名命中的倒数排名取均值，未命中计零。"
        "**NDCG@5** 对同一排名 r 使用 1/log2(r+1) 的增益，单一正确候选的理想增益为 1。\n"
        "- **ECE** = Σ (分箱样本数 / 总样本数) × |分箱正确率 − 平均置信度|，使用 10 个等宽箱。"
        "**OOD AUROC** 以域外为正例、1−置信度为分数；TNR 为域外拦截率，FPR 为域内误拒率。\n"
        "- **P95** 是预热后逐查询端到端耗时的第 95 百分位，端到端计时含查询分词、召回、精排和输出组织。",
    )


def optimization_pages(wp2, final, m1, m0, mining, calibration):
    compare = {row["model"]: row for row in wp2["models"]}
    final_by_name = {row["label"]: row for row in final["models"]}

    def match(key):
        return compare[key]["afqmc"]["macro_f1"]

    def faq(key):
        return final_by_name[key]["ranking"]["overall"]["recall_at_1"]

    first = paragraph(
        "## 五、优化过程与消融实验",
        "### 5.1 从词法基线到难负样本双塔",
        f"**M0 → M1。** 字符级孪生模型将 AFQMC Macro-F1 从 {f(m0['afqmc']['macro_f1'])} "
        f"拉到 {f(m1['afqmc']['macro_f1'])}，但 FAQ Recall@1 从 {f(faq('M0'))} 降至 {f(faq('M1'))}。"
        "成对分类头显式比较两句话，FAQ 检索使用编码器的余弦分数，二者对应的训练目标和推理路径不同。",
        f"**M1 → M2。** 预训练双塔把 AFQMC Macro-F1 从 {f(match('M1'))} 提高至 {f(match('M2'))}，"
        f"FAQ Recall@1 从 {f(faq('M1'))} 到 {f(faq('M2'))}。"
        "M2 的余弦 BCE 与单向量检索目标更接近，且可以离线索引知识库。",
        f"**M2 → M3。** BM25 与 M2 倒数排名融合为 {mining['query_count']} 条训练正例挖掘 "
        f"{mining['mined_count']:,} 个难负例，其中同类 {mining['same_category_count']} 个（{pct(mining['same_category_fraction'])}）。"
        f"保留 AFQMC 的 {mining['retained_afqmc_negatives']:,} 个负例。"
        f"加入批内对比与显式难负样本后，FAQ Recall@1 从 {f(faq('M2'))} 增至 {f(faq('M3'))}，"
        f"提升 {pp(faq('M3')-faq('M2'))} 个百分点。该对比同时改变损失与负样本来源。",
        figure("fig3_training_curves", "图 3  训练收敛与最佳检查点", "各模型的逐轮训练历史 CSV"),
    )
    a, b = (compare[key]["faq_m3_top10_rerank"]["overall"]["recall_at_1"] for key in ("M4a", "M4b"))
    second = paragraph(
        "### 5.2 交叉精排与级联",
        f"**M3 → M4a → M4b。** 两组交叉编码模型采用相同数据、批次顺序、骨干和种子，只改变 R-Drop。"
        f"AFQMC Macro-F1 由 M4a 的 {f(match('M4a'))} 到 M4b 的 {f(match('M4b'))}。"
        f"在同一 M3 Top-10 上，M4a、M4b 单独重排的 Recall@1 为 {f(a)} 和 {f(b)}，"
        f"M3 原排序达到 {f(faq('M3'))}。局部交互改善了部分易混候选，单独重排总体低于双塔排序。",
        f"**M5 级联。** M5 在验证集优化温度、融合权重与拒识点，"
        f"主设置采用 Top-{calibration['top_k']}，保留召回相似度参与融合。"
        f"留出集 Recall@1 从 M3 的 {f(faq('M3'))} 提高到 {f(faq('M5-PyTorch'))}。",
        table(("固定融合参数的消融", "FAQ Recall@1", "端到端 P95/ms"),
              ((f"Top-{k}", f(row["recall_at_1"]), f(row["latency_ms"]["p95_ms"], 2))
               for k, row in final["top_k_ablation"].items())),
        figure("fig4_model_comparison", "图 4  多模型域内检索结果", "final_benchmark.json"),
    )
    return first, second


def analyses(final, calibration, onnx, cases, demo):
    by_label = {row["label"]: row for row in final["models"]}
    m3, m5 = by_label["M3"], by_label["M5-PyTorch"]
    robust = paragraph(
        "## 六、综合结果与误差分析",
        "### 6.1 检索总榜与鲁棒性",
        f"域内排序覆盖 {m5['ranking']['overall']['count']} 条测试查询。延迟覆盖 {final['protocol']['latency_queries']} 条"
        "含域外样本的完整测试查询。排序指标在拒识决策之前计算，域内误拒在校准小节单独统计。M0 与 ONNX 在 CPU 测速，其余模型使用 CUDA。",
        leaderboard(final),
        f"M5 的 MRR@5 为 {f(m5['ranking']['overall']['mrr_at_5'])}，对应 M3 的 {f(m3['ranking']['overall']['mrr_at_5'])}。"
        "鲁棒性实验中，口语查询仍是最弱场景，口语省略会改变关键词和主语，增加对语义表征的依赖。"
        "错别字子集中部分输入保留了正确词的邻近字符，使字符词法基线仍然具有一定召回能力。",
        figure("fig5_robustness_subsets", "图 5  标准、口语与错别字子集 Recall@1", "final_benchmark.json"),
    )
    fog = m5["ood"]
    accepted, total_ood = int(round(fog["tnr"] * fog["ood_count"])), fog["ood_count"]
    missed, total_id = int(round(fog["fpr"] * fog["id_count"])), fog["id_count"]
    temp = calibration["temperature_fit"]
    validation = calibration["validation_confidence"]
    calibration_page = paragraph(
        "### 6.2 概率校准与域外拒识",
        f"在 {calibration['validation_counts']['total']} 条验证查询上优化交叉编码温度，"
        f"选择 T={f(calibration['temperature'])}、λ={f(calibration['fusion_weight'], 2)}。"
        "拒识点按域内与域外的 Youden 指数择优，高于拒识点的澄清边界按正确回答 F1 选择。"
        f"冻结阈值分别是 {f(calibration['t_reject'])} 与 {f(calibration['t_clarify'])}。",
        table(("数据与评分口径", "校准前", "校准后"), (
            ("验证集 · 交叉分数 NLL", f(temp["before_nll"], 5), f(temp["after_nll"], 5)),
            ("验证集 · 交叉分数 ECE", f(temp["before"]["ece"], 5), f(temp["after"]["ece"], 5)),
            ("验证集 · 融合分数 ECE", f(validation["before"]["ece"], 5), f(validation["after"]["ece"], 5)),
            ("测试集 · 融合分数 ECE", f(fog["ece_before"], 5), f(fog["ece_after"], 5)),
        )),
        f"留出集 OOD AUROC 为 {f(fog['auroc'])}。{total_ood} 条域外查询中拦截 {accepted} 条（{pct(fog['tnr'])}），"
        f"{total_id} 条域内查询中误拒 {missed} 条（{pct(fog['fpr'])}）。"
        "交叉分数的验证集校准改善，融合后测试 ECE 基本持平。较高拦截率伴随可观的域内误拒，"
        "融合分数适合用作当前操作阈值的依据，概率解释仍需额外验证。",
        figure("fig6_ood_calibration", "图 6  融合可靠性曲线、OOD 分布与双阈值", "calibration_ood.json 和 final_benchmark.json"),
    )
    labels = {"brute_force_cpu_fp32": "全库交叉编码 · CPU FP32", "m5_pytorch_cpu_fp32": "M5 PyTorch · CPU FP32",
              "brute_force_gpu_fp16": "全库交叉编码 · CUDA FP16", "m5_pytorch_gpu_fp16": "M5 PyTorch · CUDA FP16",
              "m5_onnx_cpu_fp32": "M5 ONNX · CPU FP32"}
    speed = onnx["speedup"]["onnx_vs_torch_cpu"]
    latency = paragraph(
        "### 6.3 精度、延迟与 ONNX 部署",
        table(("后端与搜索范围", "P50/ms", "P95/ms", "QPS"),
              ((labels[name], f(row["p50_ms"], 2), f(row["p95_ms"], 2), f(row["qps"], 2))
               for name, row in onnx["latency"].items())),
        f"上表用相同的 {onnx['protocol']['queries']} 条查询逐条测速。"
        f"相对 CPU PyTorch 级联，CPU ONNX 的 P50 与 P95 加速比分别为 "
        f"{f(speed['p50_ms'], 3)}× 和 {f(speed['p95_ms'], 3)}×。"
        "CPU 两种运行时的 P95 接近，ONNX 的中位耗时更长；计算范围从全库收缩到候选集带来了主要延迟收益。",
        "FP32 ONNX 在动态批量和长度上通过输出比对。双塔与交叉编码图的最大绝对误差分别为 " +
        "、".join(f"{row['max_abs_diff']:.3g}" for row in onnx["parity"].values()) +
        "。图 7 使用整套测试查询的延迟，横轴为对数，虚线表示同一测试口径下的实测 Pareto 前沿。",
        figure("fig7_pareto_latency", "图 7  精度与端到端延迟权衡", "final_benchmark.json"),
    )
    confusion = final["category_confusion"]
    confusion_rows = confusion["per_category"]
    best = max(confusion_rows, key=lambda key: confusion_rows[key]["recall"])
    lowest = min(confusion_rows, key=lambda key: confusion_rows[key]["recall"])
    pairs = [(value, confusion["labels"][i], confusion["labels"][j])
             for i, row in enumerate(confusion["matrix"]) for j, value in enumerate(row) if i != j]
    count, actual, mistake = max(pairs)
    intent = paragraph(
        "### 6.4 意图混淆",
        f"分类热力图按真实标签归一化，右侧将域内误拒单列。"
        f"「{best}」Recall 为 {pct(confusion_rows[best]['recall'])}，"
        f"「{lowest}」为 {pct(confusion_rows[lowest]['recall'])}。"
        f"已接受查询中一个主要跨类错误是将「{actual}」判到「{mistake}」，共 {count} 条。",
        figure("fig8_intent_confusion_matrix", "图 8  M5 意图混淆与域内误拒", "final_benchmark.json"),
        table(("电商意图", "Precision", "Recall", "F1", "支持数", "误拒"),
              ((key, f(row["precision"], 3), f(row["recall"], 3), f(row["f1"], 3),
                row["support"], row["rejected"]) for key, row in confusion_rows.items())),
    )
    correction = next(item for item in cases["rerank_corrections"]
                      if item["m5_matched_faq_id"] == item["expected_faq_id"])
    noise = next(item for item in cases["noise_hits"] if item["subset"] == "typo")
    ood = cases["ood_rejections"][0]
    failures = list({item["failure_type"]: item for item in reversed(cases["m5_failures"])}.values())
    if len(failures) < 2:
        failures = cases["m5_failures"][:2]
    names = {"answer": "直答", "clarify": "澄清", "reject_ood": "拒识"}
    failure_ideas = {"candidate_missed": "补充该意图的口语正例，并用关键词候选补充召回。",
                     "misranked": "增加真实 FAQ 与当前首选项组成的同类难负例，检查融合得分间隔。",
                     "in_domain_rejection": "按类别审查拒识阈值，再用单独验证集核对误拒与拦截的权衡。"}
    kind_names = {"candidate_missed": "召回漏选", "misranked": "排序错误", "in_domain_rejection": "域内误拒"}
    sample_rows = [
        ("精排纠错", correction["query"], correction["expected_question"],
         f"M0 {correction['m0_top1']}；M3 第 {correction['m3_top5'].index(correction['expected_faq_id']) + 1}；"
         f"M5 {names[correction['m5_decision']]} · {pct(correction['m5_confidence'])}"),
        ("错别字命中", noise["query"], noise["expected_question"],
         f"M5 {names[noise['m5_decision']]} · {pct(noise['m5_confidence'])}"),
        ("域外拦截", ood["query"], "域外",
         f"M5 {names[ood['m5_decision']]} · {pct(ood['m5_confidence'])}"),
    ]
    errors = paragraph(
        "### 6.5 真实案例与失败样本",
        table(("类型", "测试原问", "正确 FAQ", "日志记录"), sample_rows),
        table(("失败类型", "测试原问", "正确 FAQ / 系统结果", "可验证改进"), (
            (kind_names[item["failure_type"]], item["query"],
             f"{item['expected_question']} / {item['m5_matched_question'] or names[item['m5_decision']]}",
             failure_ideas[item["failure_type"]]) for item in failures[:2]
        )),
        f"同句对比接口保存了问题「{demo['compare']['query']}」的真实返回。"
        "上述测试案例从锁参后的逐条预测筛选，作用是解释排序和拒识行为。所有总体结论以完整留出集为准。",
        "**适用范围。** 当前电商语料是自建问答，真实商家策略变化、多意图查询和线上分布漂移尚未纳入评估。"
        "后续可引入独立真实客服样本进行外部验证，采用按业务类分层的误拒成本，并结合渠道延迟预算评估后端。",
    )
    return robust, calibration_page, latency, intent, errors


def deployment_page(demo):
    names = {"standard": "标准问法", "colloquial": "口语", "typo": "错别字", "ood": "OOD · PyTorch",
             "ood_onnx": "OOD · ONNX"}
    decisions = {"answer": "直答", "clarify": "澄清", "reject_ood": "域外拒识"}
    return paragraph(
        "## 七、部署、演示与创新点",
        "运行 PowerShell 脚本 scripts/run_demo.ps1，在本机浏览器打开 [客服工作台](http://127.0.0.1:8000)。"
        "FastAPI 预加载本地模型，原生页面提供意图快捷测试、知识库检索、三模型并发对比、名次跃迁和逐请求耗时。"
        " /api/chat 返回匹配 FAQ、置信度、决策和两阶段候选；/api/compare 并发运行 M0、M3 与 M5 ONNX。",
        f"WP4 的真实接口测试覆盖 {len(demo['modes'])} 种模式，"
        f"知识库载入 {demo['meta']['knowledge_base']['total']} 条 FAQ。标准问法、噪声及域外样例摘要如下。",
        table(("场景", "实际匹配问或决策", "置信度"), (
            (names[key], row["matched_question"] or decisions[row["decision"]], pct(row["confidence"]))
            for key, row in demo["chat"].items()
        )),
        "### 7.1 可复现的关键设计",
        "1. 共享骨干双塔配合词法、双塔双路难负样本，保留可追踪的训练候选。\n"
        "2. 对同一候选集开展 R-Drop 配对消融，并保留召回相似度参与级联融合。\n"
        "3. 通过独立验证集学习温度与两级阈值，分别记录正确排序、误拒与域外拦截。\n"
        "4. 在同一工作台呈现 PyTorch、ONNX 和基线结果，记录真实延迟和候选升降。",
        "### 7.2 录屏顺序",
        "打开工作台并显示默认易混淆用例。点击「同句多模型对比」展示三个真实返回，再用「错别字容错」展示关键词扰动，"
        "用「OOD 拒识测试」展示转人工提示。最后切换到 ONNX 模式，在右侧查看召回、精排和置信阈值。",
    )


def references_page(data, runs):
    source = data["afqmc"]
    model = runs["M2"]
    return paragraph(
        "## 参考文献与开源致谢",
        "1. Xu L. 等. CLUE: A Chinese Language Understanding Evaluation Benchmark. COLING, 2020. [ACL Anthology](https://aclanthology.org/2020.coling-main.419/)\n"
        "2. Devlin J. 等. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL, 2019. [ACL Anthology](https://aclanthology.org/N19-1423/)\n"
        "3. Reimers N., Gurevych I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP, 2019. [ACL Anthology](https://aclanthology.org/D19-1410/)\n"
        "4. van den Oord A. 等. Representation Learning with Contrastive Predictive Coding. 2018. [arXiv](https://arxiv.org/abs/1807.03748)\n"
        "5. Liang X. 等. R-Drop: Regularized Dropout for Neural Networks. NeurIPS, 2021. [arXiv](https://arxiv.org/abs/2106.14448)\n"
        "6. Guo C. 等. On Calibration of Modern Neural Networks. ICML, 2017. [PMLR](https://proceedings.mlr.press/v70/guo17a)\n"
        "7. Cui Y. 等. Revisiting Pre-Trained Models for Chinese Natural Language Processing. Findings of EMNLP, 2020. [ACL Anthology](https://aclanthology.org/2020.findings-emnlp.58/)",
        "### 数据、权重与工具",
        f"- AFQMC 实际下载快照 [数据卡](https://huggingface.co/datasets/{source['dataset_id']}/tree/{source['revision']})。\n"
        f"- 中文 BERT 实际权重 [模型卡](https://huggingface.co/{model['backbone']}/tree/{model['backbone_revision']})。\n"
        "- [PyTorch](https://pytorch.org/)、[Transformers](https://huggingface.co/docs/transformers/)、"
        "[scikit-learn](https://scikit-learn.org/)、[ONNX Runtime](https://onnxruntime.ai/)、"
        "[FastAPI](https://fastapi.tiangolo.com/)、[ReportLab](https://www.reportlab.com/) 为训练、部署或报告流程提供基础工具。",
        "实验链路及复现命令见项目 README。报告中的训练、检索、时延、校准、案例和接口响应均从已落盘实验文件读取。",
    )


def update_readme(final, m5, calibration):
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    begin, end = "<!-- results:start -->", "<!-- results:end -->"
    section = paragraph(
        begin,
        "## 最终结果",
        f"域内 FAQ 排序用 {m5['ranking']['overall']['count']} 条留出查询，"
        f"M5 PyTorch 的 OOD AUROC 为 {f(m5['ood']['auroc'])}。"
        f"验证集锁定 Top-{calibration['top_k']} 与双阈值。复现命令和样本口径见下文。",
        leaderboard(final, concise=True),
        "完整结果见 [final_benchmark.json](outputs/final_benchmark.json) 与 [final_comparison.csv](outputs/final_comparison.csv)。",
        end,
    )
    if begin in text or end in text:
        start, stop = text.index(begin), text.index(end)
        if start >= stop:
            raise ValueError("README comparison markers are out of order")
        updated = text[:start] + section + text[stop + len(end):]
    else:
        first_section = text.index("\n## ")
        updated = text[:first_section].rstrip() + "\n\n" + section + "\n" + text[first_section:]
    path.write_text(updated.rstrip() + "\n", encoding="utf-8", newline="\n")


def main():
    meta = student_meta(create=True)
    data, m0, m1 = (load(name) for name in ("data_stats", "m0_bm25_tfidf", "m1_siamese_bilstm"))
    summary, calibration, onnx, final, cases, demo, mining = (
        load(name) for name in ("model_comparison_wp2", "calibration_ood", "onnx_benchmark", "final_benchmark",
                                "case_studies", "demo_smoke_samples", "hard_negatives_stats")
    )
    runs = {"M0": m0, "M1": m1}
    runs.update({row["model"]: load(row["run"]) for row in summary["models"] if row["model"] not in runs})
    runs = {name: runs[name] for name in METHODS}
    env = environment_record(m1)
    m3 = next(row for row in final["models"] if row["label"] == "M3")
    m5 = next(row for row in final["models"] if row["mode"] == "m5_cascade_pt")
    cover = paragraph(
        f"# {meta['topic']}",
        table(("项目信息", "内容"), (("课程", meta["course"]), ("学号", meta["student_id"]),
              ("姓名", meta["student_name"]), ("报告日期", meta["date"]),
              ("代码仓库", f"[{meta['git_url']}]({meta['git_url']})"))),
        "<!-- cover-end -->",
    )
    overview = paragraph(
        "## 摘要",
        "本项目实现电商客服 FAQ 检索与分级应答。双塔负责从离线知识库快速选出候选，交叉编码器结合召回分数重排，"
        "最后将置信度映射为直答、澄清或域外拒识。实验把金融短句匹配基准 AFQMC 与自建电商 FAQ 分开评估。",
        f"在 {m5['ranking']['overall']['count']} 条域内留出查询上，M5 的 Recall@1 为 "
        f"**{pct(m5['ranking']['overall']['recall_at_1'])}**，M3 为 {pct(m3['ranking']['overall']['recall_at_1'])}。"
        f"M5 域外 AUROC 为 **{f(m5['ood']['auroc'])}**，拦截率为 {pct(m5['ood']['tnr'])}，"
        f"同步记录 {pct(m5['ood']['fpr'])} 的域内误拒率。FP32 ONNX 与 PyTorch 的输出通过数值对照，"
        "并测量了 CPU 与 GPU 下的实际端到端延迟。",
        "**关键词**：电商 FAQ、双塔检索、交叉编码、R-Drop、温度缩放、域外识别",
        "## 一、选题背景与任务定义",
        "物流、退换货和优惠等问题往往有多种口语表达。关键词能够处理同词匹配，也会把字面相近而业务不同的问句排在一起。"
        "服务端给出的答复需要能追溯到已维护的 FAQ 条目，业务人员才可以修订规则和定位错误。",
        "项目把输入 q 表述为知识库候选集合 D 上的排序任务。域内样本以唯一 FAQ 标识为目标，"
        "域外样本以拒识为目标。输出由候选排序、知识库回答、置信度和决策组成。"
        "两阶段检索将成对交互计算限制在少量候选，并给出可审计的召回与重排顺序。"
        "系统基于本地模型和维护过的答案运行，外部生成 API 调用数为零。",
        "### 1.1 实验分工",
        "AFQMC 检查两个句子是否表达相同意图。电商测试检查整库排序、噪声鲁棒性与域外拦截。"
        "问题来源、决策风险和评价口径均分别记录，模型在二分类上的改善不能直接推导出在整库检索上的改善。",
    )
    architecture = paragraph(
        "## 三、模型结构与自主实现",
        "### 3.1 系统总体架构",
        figure("fig1_system_architecture", "图 1  两阶段深度网络与分级应答流程", "模型定义与已保存配置"),
        "用户文本先做规则清洗。查询塔与候选塔共享权重，知识库侧编码离线完成。"
        "对候选向量执行一次点积排序，然后把短名单拼接成句对送入交叉编码器。融合阶段输出每条候选的得分，"
        "置信度策略决定是否直接给出最佳项、展示候选供用户选择，或引导人工处理。",
        f"首选 MacBERT 权重受现有 PyTorch 加载兼容性限制，四组 Transformer 实验统一使用 "
        f"[{runs['M2']['backbone']}](https://huggingface.co/{runs['M2']['backbone']}/tree/{runs['M2']['backbone_revision']})。"
        "骨干来源在训练产物中逐组保存，后续实验维持同一版本。",
    )
    pages = [overview, dataset_page(data), architecture, methods_page(runs, m0, calibration), settings_page(env, runs, final),
             *optimization_pages(summary, final, m1, m0, mining, calibration),
             *analyses(final, calibration, onnx, cases, demo), deployment_page(demo), references_page(data, runs)]
    body = "\n\n<!-- pagebreak -->\n\n".join(pages)
    MARKDOWN.write_text(paragraph(cover, body) + "\n", encoding="utf-8", newline="\n")
    update_readme(final, m5, calibration)
    print(f"Built {MARKDOWN.name}; updated README result table", flush=True)


if __name__ == "__main__":
    main()

