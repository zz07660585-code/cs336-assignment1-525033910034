# 从分词器到语言模型：五阶段实验

本仓库是基于 Stanford CS336 Assignment 1 的课程版。你将补齐关键算法，逐步得到一个可以训练、恢复和生成文本的语言模型。Python/PyTorch 的工程框架、测试接线、数据管理和日志工具已经提供。课程平台已经配置环境，无需重新安装。

**所有阶段在同一个分支、同一套代码中完成。后面的阶段直接调用你前面写的实现，没有附带前面阶段的答案。** 每完成一个阶段提交一次 Git commit；如需标记提交，可使用 `m1-submission` 等 tag，不必切换 milestone 分支。

## 从哪里开始

作业说明 PDF：[中文翻译版](cs336_assignment1_basics_zh_cn.pdf) · [英文原版](cs336_assignment1_basics.pdf)。阅读时可结合下方各阶段实验说明；本课程的必做与选做范围以五份实验说明为准。

| 阶段 | 实验说明 | 待填写代码 | 阶段能力 |
|---|---|---|---|
| M1 文本变成 token | [M1](docs/m1_tokenizer.md) | [A版](tokenizer_lab_code/naive.py)、[编码器](tokenizer_lab_code/tokenizer.py) | 小语料 BPE 训练、编码解码 |
| M2 token 变成预测 | [M2](docs/m2_transformer.md) | [基础层](transformer_lab_code/layers.py)、[Attention](transformer_lab_code/attention.py)、[模型](transformer_lab_code/model.py) | Transformer 前向、因果性与梯度 |
| M3 让参数学习 | [M3](docs/m3_optimization.md) | [损失](training_lab_code/losses.py)、[优化器](training_lab_code/optimizer.py) | 交叉熵、AdamW、调度、裁剪 |
| M4 训练并生成 | [M4](docs/m4_training.md) | [数据采样](training_lab_code/data.py)、[训练核心](training_lab_code/student.py)、[采样](generation_lab_code/sampling.py) | 可恢复训练、验证、文本生成 |
| M5 优化与研究 | [M5](docs/m5_experiments.md) | 自己的模型与 [配置](configs) | 基线与改动方案的受控实验 |

先读 [PDF 接口与 TODO 对照表](docs/pdf_interfaces.md) 和 [课程约定、环境与阶段验收](docs/course_guide.md)。构造参数、方法名与输入输出直接对应原 PDF 的橙黄色作业框。

```sh
# 从仓库根目录运行。设施检查不调用学生 TODO。
uv run python -m lab_tools.check --support

# 完成哪个阶段，运行哪个命令；默认回归此前所有必做阶段。
uv run python -m lab_tools.check m1
uv run python -m lab_tools.check m2
uv run python -m lab_tools.check m3
uv run python -m lab_tools.check m4
uv run python -m lab_tools.check m5
```

未填写的 TODO 抛出 `NotImplementedError` 是正常状态。M1 验收不会收集 M2–M5 的测试；选做的增量 BPE 不影响后续必做验收。不要通过删除测试、标记跳过或硬编码测试输出取得通过。

M4/M5 的上述命令只验证代码；正式提交还需加 `--submission` 检查实验产物，详见对应说明。`--only` 用于仅调试当前阶段，不替代正式的累计验收。

## 文件导航

- `tokenizer_lab_code/`：M1 的实现，后续继续使用。
- `transformer_lab_code/`：M2 模型，也是 M4/M5 真正训练的模型。
- `training_lab_code/`：M3 算法、M4 训练核心与已提供的数据/恢复设施。
- `generation_lab_code/`：M4 自回归采样。
- `lab_tools/`：已经接好的命令入口，不要求从零编写工具。
- `configs/`：debug、短训练、正式实验和原规模选做配置。
- `templates/`：报告和实验提交清单模板。
- `milestone_tests/`、`tokenizer_lab_tests/`：课程验收；`tests/`：原测试与已接好的 adapters。
- `var/`：运行结果、数据和 checkpoint，已被 Git 忽略。

根目录 `test.py` 和 `tests/parallel_tokenizer.py` 是保留的早期原型，不是正式入口。公开接口对照原始 [作业 PDF](cs336_assignment1_basics.pdf) 的橙黄色作业框；本课程以五份实验说明的必做/选做边界为准。

## 提交与实验记录

每阶段保留代码版本、配置与真实运行记录。后续实验继续调用前面完成的实现。

正式训练用平台发放的 tokenizer 与配套数据；本地 demo 可通过自己的 M1 实现生成。数据/tokenizer 不配套时框架会报错。配置含义和实验记录方法见 [配置说明](docs/resources.md)。配置中的数值是可调整的示例。

`python -m lab_tools.submit` 会先验收再打包。不要直接运行全仓库 pytest 作为阶段验收，原测试还包含课程未要求的速度门槛与平台相关测试。

## 本作业的代码改动

### M1 分词器

- [`tokenizer_lab_code/naive.py`](tokenizer_lab_code/naive.py) 实现朴素 BPE 训练。按语料频次累计相邻字节对，按频次和字典序选出合并目标，再从左到右执行非重叠合并并登记词条。
- [`tokenizer_lab_code/tokenizer.py`](tokenizer_lab_code/tokenizer.py) 实现编码和解码。编码按训练得到的合并顺序处理预分词片段，解码先拼接词条的字节，再统一按 UTF-8 转回文本。

在 Windows CPU 环境运行 `uv run python -m lab_tools.check m1`，49 项通过。仓库自带的小语料训练得到 280 项词表和 23 条合并规则。用该词表将混合中文、英文、emoji 和特殊 token 的样例编码成 14 个 token，再解码得到原文。

本阶段的代码由 Codex 编写，测试和样例来自本地实际运行。

### M2 Transformer 语言模型

- [layers.py](transformer_lab_code/layers.py) 完成 T1–T6，包括线性层、词嵌入、RMSNorm、SiLU、SwiGLU 和数值稳定的 softmax。
- [attention.py](transformer_lab_code/attention.py) 完成 T7–T9，包括缩放点积注意力、RoPE 旋转和因果掩码。
- [model.py](transformer_lab_code/model.py) 完成 T10–T11，接通两条 pre-norm 残差分支，并将词嵌入、各层 Transformer 和输出投影串联起来。

本阶段由 Codex 编写。在 Windows CPU 环境运行 `python -m lab_tools.check m2`，68 项全部通过，其中 49 项为 M1 回归，19 项覆盖 M2 的接口、数值及模型行为。另用随机种子 42 检查一个有 6,224 个参数的两层模型。输入形状为 [2, 8]，词表大小为 32，输出形状为 [2, 8, 32]。改变每条输入的最后三个 token 后，前五个位置的输出最大绝对差为 0。所有可学习参数均得到了有限梯度。

### M3 训练算法

- [losses.py](training_lab_code/losses.py) 完成 O1，按词表维度平移 logits，计算所有预测位置的平均交叉熵。
- [optimizer.py](training_lab_code/optimizer.py) 完成 O2–O5，包括 AdamW 的矩估计与参数更新、带预热的余弦学习率日程以及全局梯度裁剪。

本阶段由 Codex 编写。运行 `python -m lab_tools.check m3`，77 项通过，含此前的 68 项回归和 9 项 M3 检查。交叉熵及其梯度与 PyTorch 数值对齐，AdamW 第一步与手算一致，梯度 (3, 4) 裁剪到范数 2.5 后约为 (1.5, 2.0)。

运行 `python -m lab_tools.toy_optimization --out var/m3` 可复现实验，使用 CPU 和随机种子 0。SGD 的基础学习率取 1、10、100、1000，均从损失 26.2714 开始，第 10 次更新前的损失依次为 21.7399、3.53075、2.45×10⁻²³、2.44×10¹⁸。在另一个二次目标上，AdamW 使用学习率 0.05，100 次更新前依次记录损失，首次为 6.24330，末次为 0.0039972。

### M4 训练、恢复和生成

Codex 在 [data.py](training_lab_code/data.py) 实现错开一个 token 的输入和目标窗口，在 [student.py](training_lab_code/student.py) 实现梯度累积、单步更新及按 token 数加权的验证损失，在 [sampling.py](generation_lab_code/sampling.py) 实现从最后位置取 logits、温度缩放和 top-p 采样。沿用框架提供的 checkpoint 保存与加载、训练循环和日志。新增 [m4_local.json](configs/m4_local.json) 以复现本地 CPU 实验。

本地 TinyStories 样本按故事去重并切分，词表有 512 项。使用种子 42、FP32、172,352 个参数和长度 64 的上下文，运行 256 次更新，共 262,144 个训练 token。每次验证固定评估 8,192 个 token。验证交叉熵从 6.3542 降至 3.7773，最终困惑度为 43.70。第 128 步保存并重启训练进程。独立对照中，恢复后三步的损失逐步一致，最终参数最大绝对差为 0。固定批次训练 100 步的损失从 6.42465 降至 0.0006663。M4 代码验收共 86 项通过。

本地样本取自仓库中的 `tests/fixtures/tinystories_sample_5M.txt`，预处理依据见本地数据目录中的 `provenance.json`。运行 `python -m lab_tools.train --config configs/m4_local.json --data var/data/tinystories_fixture_512 --out var/m4_pilot --device cpu`。分段复现时，第一次加 `--stop-after 128`，第二次改用 `--resume var/m4_pilot/last.pt`。生成样本使用提示词 “Once upon a time”、种子 42、temperature 1.0、top-p 0.9，最多续写 64 个 token。样本包含英语短语，也有拼写错误和不连贯的句子。

复现数据时，读取上述样本的 Git 原始字节并按 UTF-8 解码。以 `<|endoftext|>` 切分，仅保留有结束标记的完整故事，逐篇 `strip()`，去空并按内容去重，保留首次出现的顺序。取每篇 UTF-8 字节的 SHA-256，首字节小于 32 的分入验证集，其余分入训练集。给每篇补回结束标记，同一集合内以 LF 连接。只用训练文本训练 512 项朴素 BPE，唯一特殊词为结束标记，再通过 `lab_tools.prepare` 编码两份文本。训练集应有 1,871,743 个 token，验证集应有 275,023 个 token。

### M5 位置编码对照

Codex 新增 [RoPE 基线配置](configs/m5_local_baseline.json) 和 [NoPE 对照配置](configs/m5_local_no_rope.json)，复用 M2 的注意力实现和 M4 的训练入口。两组从头训练，唯一配置差异是 `model.use_rope`。用 M4 所述本地 TinyStories 数据、随机种子 42、FP32 和两个 CPU 线程，各训练 2,048 步。每组模型有 172,352 个参数，处理 2,097,152 个训练 token，每次在同样的 32,768 个验证 token 上评估。

| 位置编码 | 最终验证损失 | 困惑度 | 耗时（秒） | tokens/s |
|---|---:|---:|---:|---:|
| RoPE | 2.6319 | 13.90 | 55.60 | 37,722 |
| NoPE | 2.9469 | 19.05 | 47.83 | 43,844 |

在这次单种子、64 token 上下文的本地对照中，RoPE 的最终验证交叉熵低 0.3150。固定同一提示词和采样种子时，两组都生成了英语开头，后续出现人名切换和拼写错误。本阶段对应英文题面第 43 页的 `no_pos_emb`。复现时分别将上述配置传入 `python -m lab_tools.train`，指定相同的数据目录和独立的输出目录。阶段回归通过 91 项，实验产物清单检查通过。

### 中文版课程规模的 TinyStories 数据

三组运行共用公开的 TinyStories V2 GPT-4 训练分片与独立验证集。课程平台发放包另有来源，本实验使用自行预处理的数据。复现时取训练文件前 201,326,592 字节，以最后一个完整的 `<|endoftext|>` 结束（含标记），保留原字节和换行。留下 245,742 篇故事、201,326,012 字节。验证使用发布方的完整 `TinyStoriesV2-GPT4-valid.txt`。[原始语料](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main)

Codex 补齐了 [incremental.py](tokenizer_lab_code/incremental.py) 的 B1–B3，在本次训练子集上按相邻词对的局部变化更新统计和索引。通过 `python -m tokenizer_lab_code.cli train --variant incremental --vocab-size 10000 --workers 6 --input TRAIN --output TOKENIZER` 得到 9,743 条合并规则和 10,000 个词条。验证集未参与词表训练。[prepare.py](lab_tools/prepare.py) 在一次预处理内缓存常见 pre-token 的编码。随后运行 `python -m lab_tools.prepare --tokenizer TOKENIZER --train TRAIN --valid VALID --out DATA`。

两个 uint16 数组分别有 48,908,700 和 5,466,441 个 token。`train.npy` SHA-256 为 `4a5afdb126c31e179620fc8f0e0d5d0da74f67b3baafa9140c2a685283c6e081`，`valid.npy` 为 `92123c0178f1160c45a3854552863e8b64d9bfc8020f0c0a4136dc58395cb757`。M4 和 M5 使用仓库原有的 `m4_pilot.json`、`m5_baseline.json` 和 `m5_no_rope.json`。

## 来源

基于 Stanford CS336 的 [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics)。原始许可证保留于 [LICENSE](LICENSE)。课程版增加中文引导、填空框架和分阶段验收，保留核心算法的学习任务。
