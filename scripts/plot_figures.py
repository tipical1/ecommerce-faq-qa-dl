"""Render the eight WP4 figures from the recorded experiment artifacts."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patches, ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset_io import read_json, read_jsonl
from src.data.prepare_data import write_json


BLUE = "#1F4E79"
TEAL = "#2A9D8F"
ORANGE = "#E76F51"
GRAY = "#64748B"
INK = "#182F40"
PALE = "#F2F7FA"
GOLD = "#D8A039"

FILES = (
    "fig1_system_architecture.png", "fig2_dataset_distribution.png",
    "fig3_training_curves.png", "fig4_model_comparison.png",
    "fig5_robustness_subsets.png", "fig6_ood_calibration.png",
    "fig7_pareto_latency.png", "fig8_intent_confusion_matrix.png",
)


def configure_style():
    windows_font = Path("C:/Windows/Fonts/msyh.ttc")
    if windows_font.is_file():
        font_manager.fontManager.addfont(str(windows_font))
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 11, "text.color": INK,
        "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlepad": 13,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#BBCBD6",
        "xtick.color": INK, "ytick.color": INK, "grid.color": "#DFE9F0",
        "grid.linewidth": .75, "legend.frameon": False, "savefig.dpi": 300,
    })


def style_y(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y")
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))


def save(fig, folder, index):
    path = folder / FILES[index - 1]
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=.16)
    plt.close(fig)
    print(f"Saved {path.name}", flush=True)


def figure_architecture(outputs, folder):
    bi = read_json(outputs / "m3_biencoder_hnm.json")
    cross = read_json(outputs / "m4_crossencoder_rdrop.json")
    calibration = read_json(outputs / "calibration_ood.json")
    stats = read_json(outputs / "data_stats.json")
    config = read_json(ROOT / "checkpoints" / bi["model"] / "config.json")
    hidden = config["hidden_size"]
    embedding = bi["model_options"]["projection_dim"] or hidden
    n = stats["ecom_faq"]["counts"]["kb"]
    k = calibration["top_k"]
    fig, ax = plt.subplots(figsize=(13.4, 7.5), layout="constrained")
    ax.set(xlim=(0, 13.4), ylim=(0, 7.5))
    ax.axis("off")
    ax.text(.28, 7.17, "级联检索与置信度决策", fontsize=21, fontweight="bold")
    ax.text(.29, 6.73, f"线上单查询路径 · M3 召回 / M4b 精排 · 实际骨干 {bi['backbone']}",
            fontsize=11, color=GRAY)

    def box(x, y, width, height, heading, lines, edge=BLUE, face=PALE):
        ax.add_patch(patches.FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.025,rounding_size=.13",
                     linewidth=1.25, edgecolor=edge, facecolor=face))
        ax.text(x + width/2, y + height - .22, heading, ha="center", va="top",
                fontsize=11.5, weight="bold", color=edge)
        ax.text(x + width/2, y + height - .58, lines, ha="center", va="top", fontsize=9.3, linespacing=1.55)

    def arrow(start, end, color=GRAY):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                    mutation_scale=13, shrinkA=2, shrinkB=2))

    box(.28, 5.0, 2.45, 1.33, "用户查询", "原始文本 → 清洗与脱敏\n订单号、手机号等归一化")
    box(3.03, 5.0, 3.27, 1.33, "M3 查询塔", f"[1, L], L ≤ {bi['max_length']} · 共享 BERT\nMasked MeanPool → L2 → [1, {embedding}]")
    box(6.63, 5.0, 2.9, 1.33, "Top-K 点积召回", f"[1, {embedding}] × [{embedding}, {n}]\n得分 [1, {n}] → 默认 Top-{k}")
    box(10.0, 5.0, 3.1, 1.33, "离线 FAQ 编码", f"{n} 条标准问 → M3 文档塔\n归一化向量库 [{n}, {embedding}]", TEAL, "#EAF7F4")
    for start, end in (( (2.73, 5.65),(3.03, 5.65)), ((6.3, 5.65),(6.63, 5.65)), ((10, 5.65),(9.53, 5.65))):
        arrow(start, end)
    box(6.63, 2.86, 6.47, 1.57, "M4b 交叉精排",
        f"[CLS] 查询 [SEP] 候选 [SEP] → [K, L], L ≤ {cross['max_length']}\n[CLS] + Masked MeanPool → [K, {2*hidden}] → logits [K, 2]\n训练使用 R-Drop，推理执行一次前向")
    arrow((8.08, 5), (8.08, 4.43))
    box(.28, 2.86, 5.88, 1.57, "得分融合与温度校准",
        f"正负类别 logit 差 [K] → sigmoid(logit / T)\n与截断至 [0, 1] 的召回相似度加权 → 融合分 [K]\nT = {calibration['temperature']:.3f} · λ = {calibration['fusion_weight']:.2f} · 取 Top-1 置信度",
        TEAL, "#EAF7F4")
    arrow((6.63, 3.66), (6.16, 3.66))
    trunk_y = 2.31
    ax.plot([1.85, 11.45], [trunk_y, trunk_y], color=GRAY, lw=1.25)
    arrow((3.19, 2.86), (3.19, trunk_y))
    labels = [
        (.28, "直接回复", f"置信度 ≥ {calibration['t_clarify']:.3f}\n返回回答及相关推荐", TEAL, "#EAF7F4"),
        (5.07, "猜你想问", f"{calibration['t_reject']:.3f} ≤ 置信度 < {calibration['t_clarify']:.3f}\n展示候选回复与 Top-3 供确认", "#8A5C12", "#FFF7E6"),
        (9.87, "OOD 拒识", f"置信度 < {calibration['t_reject']:.3f}\n引导转人工并推荐常见问题", "#A13F34", "#FDEFEA"),
    ]
    for x, title, detail, edge, face in labels:
        mid = x + 1.58
        arrow((mid, trunk_y), (mid, 1.92))
        box(x, .58, 3.16, 1.33, title, detail, edge, face)
    save(fig, folder, 1)


def length_histograms(data, outputs):
    afqmc = read_jsonl(data / "afqmc/test.jsonl")
    ecom = read_jsonl(data / "ecom_faq/test_queries.jsonl")
    lengths = {
        "AFQMC 测试集句子": [len(row[field]) for row in afqmc for field in ("text_a", "text_b")],
        "电商测试集查询": [len(row["query"]) for row in ecom],
    }
    artifact = {label: {"histogram": dict(sorted(Counter(values).items())), "n": len(values),
                        "p95": float(np.percentile(values, 95))} for label, values in lengths.items()}
    path = outputs / "wp4_length_histograms.json"
    write_json(path, {"sources": ["data/afqmc/test.jsonl (text_a, text_b)", "data/ecom_faq/test_queries.jsonl (query)"],
                      "length_unit": "Python Unicode characters", "series": artifact})
    return read_json(path)["series"]


def figure_dataset(outputs, data, folder):
    stats = read_json(outputs / "data_stats.json")
    faq = stats["ecom_faq"]
    categories = faq["kb_category_counts"]
    counts = faq["split_subset_counts"]["test"]
    series = length_histograms(data, outputs)
    fig = plt.figure(figsize=(13, 6.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.05, 1.25), height_ratios=(1.65, 1))
    bars, shares, hist = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[:, 1])
    bars.set_title("A  电商知识库与测试集构成", loc="left")
    values = list(categories.values())
    ranked = bars.barh(list(categories), values, color=BLUE, height=.59)
    bars.bar_label(ranked, padding=5, fontsize=9)
    bars.invert_yaxis()
    bars.set(xlim=(0, max(values)*1.2), xlabel="知识库问答数")
    bars.grid(axis="x")
    bars.set_axisbelow(True)
    shades = (BLUE, TEAL, ORANGE, GRAY)
    subset_names = ("标准改写", "口语改写", "错别字", "域外")
    offset = 0
    total = sum(counts.values())
    ordered_counts = [counts[key] for key in ("standard", "colloquial", "typo", "ood")]
    for size, name, color in zip(ordered_counts, subset_names, shades, strict=True):
        portion = size / total
        shares.barh([0], [portion], left=offset, height=.48, color=color)
        shares.text(offset + portion/2, 0, f"{portion:.1%}", ha="center", va="center", color="white", fontsize=9)
        offset += portion
    shares.set_yticks([])
    shares.set(xlim=(0, 1), ylim=(-.44, .55), xlabel=f"测试集 {total} 条查询")
    shares.xaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
    shares.legend([patches.Patch(color=color) for color in shades], subset_names, loc="upper left",
                  bbox_to_anchor=(0, 1.09), ncols=4, fontsize=8, handlelength=1.1, columnspacing=.7)
    hist.set_title("B  测试文本字符长度", loc="left")
    for (name, row), color in zip(series.items(), (BLUE, ORANGE), strict=True):
        lengths = np.array([int(length) for length in row["histogram"]])
        frequency = np.array(list(row["histogram"].values())) / row["n"]
        hist.bar(lengths, frequency, width=.92, color=color, alpha=.42, label=f"{name} · n={row['n']:,}")
        hist.axvline(row["p95"], color=color, linestyle="--", lw=1.7, label=f"P95 = {row['p95']:g}")
    hist.set(xlabel="每条文本的字符数", ylabel="样本占比")
    hist.legend(loc="upper right", fontsize=9)
    style_y(hist)
    save(fig, folder, 2)


def figure_training(outputs, folder):
    history = (
        ("M1 · BiLSTM-Attention", "m1_history.csv", "m1_siamese_bilstm.json"),
        ("M2 · 基础双塔", "m2_history.csv", "m2_biencoder_base.json"),
        ("M3 · 难负样本双塔", "m3_history.csv", "m3_biencoder_hnm.json"),
        ("M4a · 无 R-Drop", "m4_no_rdrop_history.csv", "m4_crossencoder_no_rdrop.json"),
        ("M4b · R-Drop", "m4_rdrop_history.csv", "m4_crossencoder_rdrop.json"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    fig.suptitle("训练损失与验证集指标", fontsize=19, weight="bold")
    handles = None
    for panel, (ax, (title, name, result)) in enumerate(zip(axes.flat, history)):
        with (outputs / name).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        epochs = [int(row["epoch"]) for row in rows]
        best = read_json(outputs / result)["best_epoch"]
        loss, = ax.plot(epochs, [float(row["train_loss"]) for row in rows], color=BLUE, marker="o", ms=3)
        twin = ax.twinx()
        f1, = twin.plot(epochs, [float(row["val_f1"]) for row in rows], color=TEAL, marker="s", ms=3)
        recall, = twin.plot(epochs, [float(row["val_recall_at_1"]) for row in rows], color=ORANGE, marker="^", ms=3)
        checkpoint = ax.axvline(best, color=GRAY, linestyle=":", lw=1.3)
        ax.set(title=title, xlabel="训练轮次", ylabel="训练损失" if panel % 3 == 0 else "")
        twin.set(ylabel="验证指标" if panel in (2, 4) else "", ylim=(0, 1))
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        twin.yaxis.set_major_locator(ticker.MultipleLocator(.25))
        ax.grid(axis="y")
        handles = loss, f1, recall, checkpoint
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles, ("训练损失（左轴）", "AFQMC Macro-F1（右轴）", "FAQ Recall@1（右轴）",
                               "选用检查点"), loc="center left", fontsize=12, labelspacing=1.1)
    save(fig, folder, 3)


def short_names(models):
    return [row["label"].replace("M4b-full", "M4b\n全库").replace("M5-", "M5\n") for row in models]


def figure_comparison(models, folder):
    fig, ax = plt.subplots(figsize=(13.5, 6.3), layout="constrained")
    ax.set(title="域内 FAQ 检索综合对比", ylabel="检索指标", ylim=(0, 1.06))
    index = np.arange(len(models))
    width = .19
    for step, (key, label, color) in enumerate(zip(
        ("recall_at_1", "recall_at_3", "mrr_at_5", "ndcg_at_5"),
        ("Recall@1", "Recall@3", "MRR@5", "NDCG@5"),
        (BLUE, TEAL, ORANGE, GRAY), strict=True,
    )):
        values = [model["ranking"]["overall"][key] for model in models]
        bars = ax.bar(index + (step-1.5)*width, values, width, color=color, label=label)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=7.5, rotation=90)
    ax.set_xticks(index, short_names(models))
    ax.legend(loc="upper left", ncols=4)
    style_y(ax)
    save(fig, folder, 4)


def figure_robustness(models, folder):
    chosen = [row for row in models if row["label"] in {"M0", "M1", "M2", "M3", "M5-PyTorch"}]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.5), sharex=True, layout="constrained")
    fig.suptitle("三类域内查询的 Recall@1", fontsize=19, weight="bold")
    for ax, key, label in zip(axes, ("standard", "colloquial", "typo"),
                             ("标准改写", "口语改写", "错别字扰动"), strict=True):
        values = [row["ranking"][key]["recall_at_1"] for row in chosen]
        bars = ax.barh([row["label"].replace("-PyTorch", "") for row in chosen], values,
                       color=(GRAY, "#9BB2BF", BLUE, "#477EAF", TEAL), height=.58)
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=5, fontsize=9)
        ax.set(title=label, xlabel="Recall@1", xlim=(0, 1.08))
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
    save(fig, folder, 5)


def figure_calibration(outputs, model, folder):
    cal = read_json(outputs / "calibration_ood.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 5.9), layout="constrained")
    left.set(title="A  融合分数可靠性 · 留出集", xlabel="分箱平均置信度", ylabel="分箱实际正确率",
             xlim=(0, 1), ylim=(0, 1))
    left.plot([0, 1], [0, 1], linestyle="--", color=GRAY, label="理想校准")
    for key, heading, color, marker in (("before", "温度缩放前", ORANGE, "o"), ("after", "温度缩放后", TEAL, "s")):
        reliability = model["reliability"][key]
        bins = [row for row in reliability["bins"] if row["count"]]
        left.plot([row["mean_confidence"] for row in bins], [row["accuracy"] for row in bins],
                  marker=marker, color=color, lw=1.8, label=f"{heading} · ECE {reliability['ece']:.5f}")
    left.grid()
    left.legend(loc="upper left", fontsize=9)
    right.set(title=f"B  域外识别 · AUROC {model['ood']['auroc']:.4f}", xlabel="M5 置信度",
              ylabel="各组内样本占比", xlim=(0, 1))
    for key, name, color in (("id", "域内", TEAL), ("ood", "域外", ORANGE)):
        values = model["confidence_distribution"][key]
        right.hist(values, bins=np.linspace(0, 1, 26), weights=np.ones(len(values))/len(values),
                   alpha=.40, color=color, label=f"{name} · n={len(values)}")
    for key, name, color in (("t_reject", "拒识阈值", ORANGE), ("t_clarify", "澄清阈值", BLUE)):
        value = cal[key]
        right.axvline(value, linestyle="--", color=color, lw=1.8, label=f"{name} {value:.3f}")
    style_y(right)
    right.legend(loc="upper right", fontsize=9)
    save(fig, folder, 6)


def figure_pareto(models, folder):
    fig, ax = plt.subplots(figsize=(12.7, 6.2), layout="constrained")
    points = [(row["latency_ms"]["p95_ms"], row["ranking"]["overall"]["recall_at_1"], row["label"])
              for row in models]
    frontier = []
    best = -1.0
    for x, y, _ in sorted(points):
        if y > best:
            frontier.append((x, y))
            best = y
    ax.plot(*zip(*frontier), color=TEAL, linestyle="--", alpha=.62, label="实测 Pareto 前沿")
    offsets = {"M0": (8, 8), "M1": (8, -14), "M2": (7, -16), "M3": (-10, 11),
               "M4b-full": (8, -13), "M5-PyTorch": (10, 12), "M5-ONNX": (-14, 13)}
    for x, y, label in points:
        color = TEAL if label == "M5-PyTorch" else ORANGE if label == "M5-ONNX" else BLUE
        dx, dy = offsets[label]
        ax.scatter([x], [y], color=color, s=92, zorder=3, edgecolor="white", linewidth=1)
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left", fontsize=10, color=color, weight="bold")
    ax.set(xscale="log", xlim=(1.6, 1300), ylim=(.12, .84), xlabel="单查询 P95 延迟（ms，对数坐标）",
           ylabel="FAQ Recall@1", title="FAQ 准确率与端到端延迟权衡")
    ax.legend(loc="lower right")
    style_y(ax)
    save(fig, folder, 7)


def figure_confusion(result, folder):
    details = result["category_confusion"]
    labels = details["labels"]
    matrix = np.asarray(details["matrix"])
    rejected = np.asarray(details["rejected_by_true_category"])
    support = matrix.sum(axis=1) + rejected
    normalized = matrix / support[:, None]
    fig, (ax, abstain) = plt.subplots(1, 2, figsize=(12.3, 7.3),
                                     gridspec_kw={"width_ratios": [8, 1]}, layout="constrained")
    fig.suptitle("M5 意图预测混淆矩阵", fontsize=19, weight="bold")
    colors = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set(xticks=np.arange(8), yticks=np.arange(8), xlabel="预测的电商意图", ylabel="真实电商意图")
    ax.set_xticklabels(labels, rotation=29, ha="right")
    ax.set_yticklabels(labels)
    for row in range(8):
        for column in range(8):
            value = normalized[row, column]
            ax.text(column, row, f"{value:.1%}", ha="center", va="center",
                    color="white" if value > .64 else INK, fontsize=9)
    colorbar = fig.colorbar(colors, ax=ax, fraction=.046, pad=.022)
    colorbar.ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
    rejected_share = rejected / support
    abstain.imshow(rejected_share[:, None], cmap="Oranges", vmin=0, vmax=1, aspect="auto")
    abstain.set(xticks=[0], yticks=[], xlabel="域内误拒")
    abstain.set_xticklabels(["占本类比例"])
    for row, value in enumerate(rejected_share):
        abstain.text(0, row, f"{value:.1%}", ha="center", va="center", fontsize=10, color=INK)
    save(fig, folder, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    configure_style()
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    outputs, folder = args.outputs_dir, args.figures_dir
    result = read_json(outputs / "final_benchmark.json")
    models = result["models"]
    cascade = next(row for row in models if row["mode"] == "m5_cascade_pt")
    figure_architecture(outputs, folder)
    figure_dataset(outputs, args.data_dir, folder)
    figure_training(outputs, folder)
    figure_comparison(models, folder)
    figure_robustness(models, folder)
    figure_calibration(outputs, cascade, folder)
    figure_pareto(models, folder)
    figure_confusion(result, folder)


if __name__ == "__main__":
    main()

