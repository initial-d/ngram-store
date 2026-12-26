# NGramStore

[English](README.md) · [快速试用](#快速试用) · [部署实测](#部署实测) · [实验索引](evidence/README.md) · [引用指南](docs/guides/citation_guide.md)

NGramStore 是 [Memory-Efficient FastText](https://arxiv.org/abs/2506.01254)（me_fasttext）的后续项目，为训练后冻结的 n-gram 向量表提供紧凑存储和批量查询。FastText 的字符子词向量和 Engram 类模型的 token n-gram 记忆都可以用同一个存储引擎。模型继续负责训练、寻址和向量聚合。

论文继续保留原始标题，作为 exact-identity-then-compact 思路的历史来源。
NGramStore 是后续系统实现，将这一思路扩展到 FastText、embedding bag 和 LLM memory
表。论文引用原始方法，软件引用具体 commit 和对应证据报告。

本次论文的 incidence-grouped training 源码、修正后的 CUDA 显存统计、训练日志和结果 JSON
统一放在 [`evidence/incidence_grouped_training_20261226/`](evidence/incidence_grouped_training_20261226/)。


## 快速试用

使用 Python 3.10+，可直接安装 v0.6.0 的 Linux x86-64 或 macOS 26+ ARM64 wheel，再运行三行向量校验。命令包含下载、创建虚拟环境和运行校验。[安装与试跑命令](README.md#quick-start) · [安装包与校验清单](https://github.com/initial-d/ngram-store/releases/tag/v0.6.0)

从源码安装需要 C 编译器和 zlib 头文件。[源码安装命令](README.md#from-source)

[三行向量示例](README.md#quick-start)用 Python 标准库生成测试表，再用 `ngram-store pack` 打包、`inspect` 查看、`query` 查询。例子按原始行 ID `2 0 2` 读取，返回的向量保留请求顺序和重复项，随后用 Python API 验证同一批向量。运行示例无需模型权重、GPU、NumPy 或 PyTorch。

安装后可用 `python examples/reproduce_quickstart.py` 一次运行全部检查。安装 NumPy 扩展后，加上 `--bags` 可同时验证原生池化。[复现脚本](examples/reproduce_quickstart.py)

接入已有向量表时，安装 NumPy 后可用 `ngram-store plan` 比较原始布局和去重布局的大小。用 `--output` 指定目录，再运行推荐布局的 `command` 即可打包。普通 `pack` 保留原始行字节。需要按已登记的字符串键查询时，可在 Linux x86-64 上使用 DATrie 结构层。[引擎使用指南](docs/guides/evaluator_quickstart.md)

## 部署实测

| 场景 | v0.6.0 实测结果 |
| --- | --- |
| 无压缩去重 FP32 表的 CPU 取行 | 在固定 AG News 和 DBpedia 查询轨迹上，速度是原取行路径的 1.57–1.65 倍。[实验报告](evidence/native_direct_gather_20261115/README.md) |
| A800 上的 AG News 批量 32 推理 | 相比原始 mmap 加 CUDA 池化，NGramStore 主机池化将文本到 logits 的 p50 降低 7.9%–10.4%，logits 逐字节一致。[报告与复现](evidence/gpu_host_pooling_20261211/README.md) |
| zlib 表在热页条件下的 CPU 取行 | 共现布局的批量 1 p50 比首次出现顺序低 2.3%–2.4%，批量 32 p50 比频率排序高 5.6%–5.8%。[报告与原始计时](evidence/physical_row_cooccurrence_20261212/README.md) |

## 应用与实验

| 场景 | 从哪里开始 |
| --- | --- |
| FastText 子词向量 | [准备数据、训练、导出与查询](docs/guides/fasttext_native_bundle.md) |
| Engram 类模型记忆 | [Engram 示例](docs/guides/engram_quickstart.md) · [TinyEngram/Qwen 检查点导出与解码](evidence/tinyengram_qwen_evidence_20261030/README.md) |
| CPU 文本分类 | [AG News 示例](docs/guides/news_classifier_app.md) · [开放词表分类](docs/guides/news_shift_app.md) |

- 在零初始化分类器的已训练词 n-gram 向量表上，无压缩字节去重节省了 85.0–85.8% 的存储空间。GPU 推理的端到端延迟中位数为原始 mmap 基线的 1.14–1.23 倍，logits 一致。节省幅度取决于重复行比例。[测量方法与结果](evidence/host_query_profile_20261112/README.md)
- 在冻结 Qwen 0.6B/4B 的 MultiCounterFact 实验中，20,877 条编辑下，覆盖率相同时，独立 n-gram 行比哈希桶的 H 分数分别高 0.41 和 1.24 个百分点。较小规模和联合训练的结果见实验索引。[大规模实验](evidence/ngram_identity_evidence_20261107/README.md) · [实验索引](evidence/README.md#1-does-exact-n-gram-identity-beat-hash-buckets)

## 引用与贡献

使用软件时请记录提交 SHA，引用测量数字时请同时注明实验报告。原始方法的论文和后续实现的引用信息见[引用指南](docs/guides/citation_guide.md)及 [`CITATION.cff`](CITATION.cff)。

欢迎提交新的模型接入、可复现的基准结果或实际采用案例。提交方式见[贡献指南](CONTRIBUTING.md)。
