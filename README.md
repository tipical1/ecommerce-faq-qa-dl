# 简易购物自动问答系统

《深度学习实践》课程项目，以中文电商客服 FAQ 检索与问答为场景。WP0 提供环境与两层数据集，WP1 提供统一评测与两套基线，WP2 提供预训练双塔、交叉精排和 R-Drop 消融，WP3 集成交付级联问答、OOD 拒识和 ONNX 推理，WP4 提供图表和本地工作台，WP5 汇总报告与交付验收。


## 快速复现

![两阶段检索、精排与拒识架构](figures/fig1_system_architecture.png)

需要 Windows、Python 3.10+、CUDA 版 PyTorch、NVIDIA GPU 和微软雅黑字体。正式训练使用的 GPU、软件版本与配置见 [环境记录](outputs/report_environment.json)。首次运行依赖安装和模型下载需确保网络可访问 PyPI 与 Hugging Face。

| 操作 | PowerShell 命令 |
| --- | --- |
| 从数据准备到报告生成 | `.\scripts\reproduce.ps1 -Stage All` |
| 只准备环境和数据 | `.\scripts\reproduce.ps1 -Stage Data` |
| 训练模型并完成基线评测 | `.\scripts\reproduce.ps1 -Stage Train` |
| 已有检查点时导出、评测并生成图表 | `.\scripts\reproduce.ps1 -Stage Evaluate` |
| 更新封面、Markdown、PDF 与验收结果 | `.\scripts\reproduce.ps1 -Stage Report` |
| 启动本地演示 | `.\scripts\run_demo.ps1` |

[复现脚本](scripts/reproduce.ps1)会在本地重新生成大权重与 ONNX 文件（默认调用当前环境中的 `python`，也可通过 `-Python` 指定解释器路径）。已有产物时可直接运行[演示启动脚本](scripts/run_demo.ps1)。Demo 启动后访问 [本地工作台](http://127.0.0.1:8000)。报告封面信息通过本地 `report/student_meta.json` 配置（已加入 `.gitignore`，不随代码仓库上传）。

| 目录 | 内容 |
| --- | --- |
| `data/` | AFQMC 划分、自建电商 FAQ 与鲁棒性查询 |
| `src/` | 数据处理、训练、评测、模型与级联引擎 |
| `app/` | FastAPI 路由与离线可用的单页工作台 |
| `scripts/` | 各阶段验收、复现入口、绘图与报告脚本 |
| `outputs/`、`figures/` | 真实实验记录和八张图表 |
| `checkpoints/`、`exports/` | 本地检查点和 ONNX 文件 |
| `report/` | 本地生成的 Markdown/PDF 报告、学生信息配置与页面预览（已忽略个人信息文件） |

第三方数据与权重按原数据卡和模型卡标识引用。实际 AFQMC 快照与中文 BERT 权重均标注 Apache-2.0。电商 FAQ 为按业务场景编写的项目样例。[AFQMC 数据卡](https://huggingface.co/datasets/IDEA-CCNL/AFQMC/tree/fd907148d4cfaaadad98cd8d39b967ecf95bd094) · [中文 BERT 模型卡](https://huggingface.co/bert-base-chinese/tree/8f23c25b06e129b6c986331a13d8d025a92cf0ea)

<!-- results:start -->

## 最终结果

域内 FAQ 排序用 480 条留出查询，M5 PyTorch 的 OOD AUROC 为 0.9448。验证集锁定 Top-5 与双阈值。复现命令和样本口径见下文。

| 模型 | R@1 | R@3 | R@5 | MRR@5 | NDCG@5 | P95/ms |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | 0.4437 | 0.5875 | 0.6500 | 0.5216 | 0.5536 | 2.27 |
| M1 | 0.2250 | 0.3708 | 0.4104 | 0.2958 | 0.3245 | 2.49 |
| M2 | 0.4562 | 0.6354 | 0.7250 | 0.5548 | 0.5971 | 16.48 |
| M3 | 0.6604 | 0.8354 | 0.8792 | 0.7481 | 0.7811 | 17.26 |
| M4b-full | 0.5437 | 0.7146 | 0.7646 | 0.6300 | 0.6638 | 68.00 |
| M5-PyTorch | 0.7000 | 0.8479 | 0.8792 | 0.7768 | 0.8028 | 46.13 |
| M5-ONNX | 0.7000 | 0.8479 | 0.8792 | 0.7768 | 0.8028 | 731.93 |

完整结果见 [final_benchmark.json](outputs/final_benchmark.json) 与 [final_comparison.csv](outputs/final_comparison.csv)。

<!-- results:end -->

## 复现 WP0

在项目根目录的终端中运行（先激活已安装 CUDA 版 PyTorch 的 Python 3.10+ 环境）。

```powershell
python -m pip install -r requirements.txt
python -m src.data.prepare_data
python scripts/verify_wp0.py
```

## 数据来源与处理

- AFQMC 读取 Hugging Face 上固定版本的官方训练集和开发集。先清洗文本，并按归一化、忽略句序的句对去重。保留官方开发集为测试集，将去重且排除测试重复句对后的官方训练集以 `seed=42` 按标签分层切分为训练集和验证集。实际使用的数据源、版本、剔除情况与统计见 `outputs/data_stats.json`。[IDEA-CCNL/AFQMC](https://huggingface.co/datasets/IDEA-CCNL/AFQMC/tree/fd907148d4cfaaadad98cd8d39b967ecf95bd094)
- 电商 FAQ 是按常见客服业务编写的基准语料。答案适用于示例场景，具体办理条件以订单或服务页面为准。标准问和改写保存在 `data/ecom_faq/faq_source.txt`，域外问法保存在 `data/ecom_faq/ood_source.txt`。两份源文件均为任务编写的样本，真实客户日志样本数为 0。
- `train_pairs.jsonl` 的 `text_a` 是用户侧问法，`text_b` 是候选 FAQ 的训练改写。`query_faq_id` 和 `faq_id` 分别标注两端对应的知识库条目。负例按标准问的字符二元组相似度选取，覆盖同类和跨类。验证和测试查询使用独立问法，域外查询的 `faq_id` 为 `null`。验收对两个训练文本字段都检查跨集合重叠。

`faq_source.txt` 的每条记录依次保存标准问、答案、关键词、三条训练问、验证问、测试集标准改写、测试集口语改写和测试集错别字问。

## 复现 WP1

通过 WP0 验收后，在同一项目根目录运行：

```powershell
python -m src.eval.eval_m0
python -u -m src.train.train_m1 --epochs 16 --min-epochs 12 --batch-size 64
python scripts/verify_wp1.py
```

M0 用 jieba 分词的 BM25 和字符一元、二元 TF-IDF 余弦得分检索，在电商域内验证查询上选择混合权重，包含纯 BM25 和纯 TF-IDF 两个端点。AFQMC 的词法统计由公开基准的训练划分拟合，二分类阈值用验证划分的 Macro-F1 决定。

M1 在 CUDA 上从随机权重训练，共享字符嵌入、两层双向 LSTM 和带 padding mask 的加性注意力池化。训练将电商训练对重复三次后与 AFQMC 训练对一起打乱。模型检查点用 AFQMC 验证 Macro-F1 和电商验证 Recall@1 的均值选择。AFQMC 测试使用匹配头，电商测试使用句向量的余弦排序。

两套基线在相同的 AFQMC 测试集与电商域内测试集上评估。FAQ 测速使用预计算的知识库索引，逐条计时并包含查询编码与排序。M0 使用 CPU，M1 使用 CUDA。结果和耗时保存在 `outputs/m0_bm25_tfidf.json` 和 `outputs/m1_siamese_bilstm.json`，逐轮记录保存在 `outputs/m1_history.csv`。

## 复现 WP2

在项目根目录运行。首次运行需可访问 Hugging Face 以获取预训练骨干权重。

~~~powershell
python -u -m src.train.train_bi_encoder m2 --epochs 4 --batch-size 64 --trainable-layers 4
python -u -m src.train.train_bi_encoder mine --batch-size 64
python -u -m src.train.train_bi_encoder m3 --epochs 5 --batch-size 64 --trainable-layers 4
python -u -m src.train.train_cross_encoder m4a --epochs 4 --batch-size 64 --trainable-layers 4
python -u -m src.train.train_cross_encoder m4b --epochs 4 --batch-size 64 --trainable-layers 4
python scripts/verify_wp2.py
~~~

本次实际骨干为 `bert-base-chinese`。首选 MacBERT 仓库的 PyTorch 权重为 `.bin`，当前项目固定的 PyTorch 2.5.1 通过 Transformers 加载该格式受限。四组模型统一使用备选骨干的 Safetensors 权重独立初始化，微调顶部四层与任务参数。[实际使用的骨干版本](https://huggingface.co/bert-base-chinese/tree/8f23c25b06e129b6c986331a13d8d025a92cf0ea)

M2 在 AFQMC 和电商训练对上优化余弦 BCE。困难负样本挖掘融合 BM25 与 M2 的排序，只以电商训练正例为查询，并排除正确 FAQ。M3 保留基础训练对的余弦 BCE，加入 AFQMC 的批内 InfoNCE 和电商的显式困难负例 InfoNCE。M4a 与 M4b 使用相同训练数据、随机种子和批次顺序，R-Drop 系数分别为 0 和 0.5。M4b 的两条前向路径复用处于评估模式的冻结层，分别运行带独立 Dropout 的可训练层和分类头。

M4 在 FAQ 测试集上同时记录全库排序和 M3 Top-10 重排。全库延迟包含每条查询的拼接分词、对整个知识库的交叉编码及排序。训练历史、难负样本统计与模型结果保存在 `outputs/`。验收脚本据此生成 `model_comparison_wp2.json` 和 `model_comparison_wp2.csv`。

## 复现 WP3

在项目根目录用同一 Python 3.10+ 环境运行。WP3 从 WP0–WP2 的本地数据和检查点加载模型。

~~~powershell
python -u -m src.eval.export_and_benchmark_onnx export
python -u -m src.eval.calibrate_ood
python -u -m src.eval.run_final_benchmark
python -u -m src.eval.export_and_benchmark_onnx benchmark
python scripts/verify_wp3.py
~~~

问答入口为 `EcommerceQAEngine().answer(query, mode="m5_cascade_pt", top_k=5)`。引擎按模式加载检查点并预编码知识库。M5 将 M3 的余弦相似度与 M4b 的温度缩放概率融合，再按阈值回复、请求确认或拒识。温度、融合权重和阈值只用电商验证集拟合，ONNX 版复用相同参数。

两份 FP32 ONNX 图使用动态批量和序列长度。交叉编码器从分隔符重建句段 ID，在导出检查中与 tokenizer 的句段 ID 比对。延迟基准统一使用预热后逐条请求，并记录 CPU FP32、CUDA FP16 以及 ONNX Runtime CPU FP32 的实测耗时。

`outputs/final_benchmark.json` 保存七种模式的检索和拒识指标、Top-K 消融与分类混淆矩阵。排序指标以全部域内查询计算，误拒单独统计。混淆矩阵另记每类被拒的查询数，以便核对全部域内样本。逐案例证据与失败例见 `outputs/case_studies.json`。

## 启动 WP4 演示

在项目根目录运行：

~~~powershell
python scripts/plot_figures.py
python scripts/verify_wp4.py
.\scripts\run_demo.ps1
~~~

服务启动后打开 [本地工作台](http://127.0.0.1:8000)。首页会用真实模型运行一条易混淆的示例。选择「同句多模型对比」可查看同一问题的 M0、M3 与 M5 ONNX 回答。在「OOD 拒识测试」发送域外问题，右侧可看到置信度、阈值和拒识状态。「检索知识库」支持意图与关键词组合筛选。

图表由现有实验 JSON 和 CSV 生成。字符长度直方图的箱计数从已落盘的测试语料计算，先保存在 `outputs/wp4_length_histograms.json`。WP4 验收把实测接口响应写入 `outputs/demo_smoke_samples.json`。
