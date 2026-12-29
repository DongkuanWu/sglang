# DFlash2 + DSpark 在 H800 上的动态验证长度

这组实验比较两种验证策略。两组均由 DFlash2 生成一个宽度为 16 的块（1 个锚点和 15 个草稿），目标模型使用独立 Humming W4A8。固定组每条请求验证前 5 个草稿。动态组根据预测的接受概率和离线实测耗时选择总预算，再把验证位置分给各请求。配置文件默认关闭，普通 SGLang 启动命令无需改动。

**复现前提**

仓库提供预测头、成本表、服务改动和压测脚本。四卡实验还需要有权使用的目标模型、DFlash2 权重、目标模型适配包和同一份有序题池。公开 SGLang 未内置这次实验的 InfixV1 实现。仅安装本仓库可以检查配置和生成启动命令，不能直接还原原始四卡结果。

## 1. 同配置历史实测

下表来自移植前的独立 Humming 服务实验。PP 是 presence penalty，前后两个值分别作用于草稿和目标。每组在单节点 4 张 H800 上运行，TP4、EP4、持续 64 并发。吞吐包含预填和请求补位。两项平均长度均按请求验证轮加权，排除锚点和图填充。

| PP | 策略 | 输出 token | 正式秒数 | token/s | 相对固定 5 | 平均 verify | 平均接受 |
|---|---|---:|---:|---:|---:|---:|---:|
| 0/0 | 固定 5 | 9,841,933 | 1,800 | 5,467.74 | — | 5.000 | 2.395 |
| 0/0 | 动态完整搜索 | 11,518,343 | 1,800 | 6,399.08 | +17.03% | 4.322 | 2.733 |
| 1.5/1.5 | 固定 5 | 8,448,712 | 1,800 | 4,693.73 | — | 5.000 | 2.006 |
| 1.5/1.5 | 动态完整搜索 | 10,069,181 | 1,800 | 5,593.99 | +19.18% | 3.495 | 2.074 |

每对同节点、固定组先运行，各一次。不同 PP 的节点、预测头和成本表均有变化。两对收益只能在各自组内解释。这里测量固定负载下的输出速率，未衡量自然结束时延或生成质量。

本分支沿用新版 SGLang 的 compact target verify 和拒绝采样接口。旧实验动态组在采样时保持目标概率行紧凑排列，新版在验证后会还原到块布局。草稿历史也改用新版 penalty pool。服务端与客户端版本、内核、流式计数边界均有差异，**尚未在本分支复测上表数值**。

## 2. 环境与输入

| 项目 | 原实验 | 本分支 |
|---|---|---|
| 硬件 | H800 × 4，SM90，驱动 580.105.08 | 同型四卡，使用兼容所安装 CUDA 的驱动 |
| 软件 | CUDA 13.0，PyTorch 2.13.0+cu130，FlashInfer 0.6.18，humming-kernels 0.1.12，sgl-deep-gemm 0.2.0 | 以 [python/pyproject.toml](../../python/pyproject.toml) 为准，PyTorch 2.15.0、FlashInfer 0.7.8、humming-kernels 0.1.18、sgl-deep-gemm 0.3.0 |
| 目标 | MOPD14.3 iter64，InfixV1ForCausalLM，42 层，隐藏维 4096，词表 129280 | 需提供兼容的 SGLang 模型适配包、模型配置和权重 |
| 专家 | 288 个，top-13，EP4 每卡 72 个，FFN 1408，MXFP4 g32 | gate/up 分开存放，E2M1 低位优先，uint8 E8M0 缩放，FP8 E4M3 激活，BF16 输出 |
| 草稿 | DFlash2 step60000，D16，未移位，top-16 selector，投影秩 512 | 相同草稿模型与词表，selector 投影不量化 |
| 服务 | T=1，top-p=1，种子 7234，96K 上下文，不限制总预算为固定值 | 38 档 CUDA Graph，最大 64 并发，KV 上限 1,835,008，预填补位阈值 4 |

在已安装 NVIDIA 驱动、CUDA 工具链和编译工具的 Linux 主机上，从仓库根目录运行。使用独立虚拟环境，避免把旧引擎的包版本覆盖到新分支。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ./python
python -m pip freeze > environment.txt
git rev-parse HEAD
nvidia-smi
cd examples/dflash2_h800
```

目标模型适配包须能被当前 Python 导入。通过 `SGLANG_EXTERNAL_MODEL_PACKAGE` 指向包名，由子模块导出 `EntryClass = InfixV1ForCausalLM`，并使 Transformers 能解析 `infix_v1` 的配置。适配包需要提供 DFlash 的目标隐藏层输出、输入嵌入及 LM head。构造 FusedMoE 时按实际权重使用 `gate_up_interleaved=False`，无专家 bias，无融合共享专家，激活为门控 SiLU。交错权重不能仅靠改标记接入。若模型确实需要自定义代码，审查后才给启动器加 `--trust-remote-code`。

使用目标模型的 tokenizer 和原聊天模板预先编码。每行一条 JSON，以相同顺序准备 256 题，保留逐题输出上限。下面仅演示记录格式。

```json
{"input_ids":[101,203,305,407],"max_new_tokens":4096}
```

`input_ids` 要在目标词表内。输入长度与输出上限之和须小于 98,304。固定组和动态组使用同一文件。另备独立开发题测成本，不从正式题池回填。

## 3. 启动与复测

### 3.1 启动一组服务

用实际路径和包名替换示例值。启动器只监听本机。可先加 `--dry-run` 查看展开后的 SGLang 命令和环境变量。

```bash
export TARGET=/models/target
export DRAFT=/models/dflash2-step60000
export SGLANG_EXTERNAL_MODEL_PACKAGE=my_model_package.models
export CUDA_VISIBLE_DEVICES=0,1,2,3
python launch.py --target "$TARGET" --draft "$DRAFT" --mode fixed5 --pp 1.5
```

服务就绪后在同一台主机另一个终端进入同一环境和示例目录。先验证 `/server_info`、流式计数和请求补位，再进行完整测量。短测只检查链路，正式记录前重新启动服务。

```bash
python continuous.py pool.jsonl --mode fixed5 --pp 1.5 \
    --concurrency 4 --warmup 10 --seconds 30 --tail 2
```

### 3.2 正式测量与对照

按下表从上到下运行。每行启动一份独立服务，在另一终端执行该行压测。脚本结束后停止该服务，确认资源释放，再换下一行。两组使用相同缓存策略，并保持节点没有其他共享负载。

| 服务参数，追加到 `python launch.py --target "$TARGET" --draft "$DRAFT"` | 压测命令 |
|---|---|
| `--mode fixed5 --pp 0` | `python continuous.py pool.jsonl --mode fixed5 --pp 0 > fixed0.json` |
| `--mode dynamic --pp 0` | `python continuous.py pool.jsonl --mode dynamic --pp 0 > dynamic0.json` |
| `--mode fixed5 --pp 1.5` | `python continuous.py pool.jsonl --mode fixed5 --pp 1.5 > fixed15.json` |
| `--mode dynamic --pp 1.5` | `python continuous.py pool.jsonl --mode dynamic --pp 1.5 > dynamic15.json` |

```bash
python compare.py fixed0.json dynamic0.json
python compare.py fixed15.json dynamic15.json
```

- 64 个客户端槽共享一个有序循环队列，完成即补。忽略 EOS，按每题上限结束。实际解码批大小可低于 64。
- 预热 180 秒，正式窗口 1,800 秒，继续供压 30 秒后取消剩余请求。无独立的 64 题长校准。预热和收尾不计入吞吐。
- 对每个流的累计输出、验证轮数、已验证位置和接受草稿数取增量，按事件到达客户端的单调时钟计入窗口，包含跨窗口请求。流式间隔为 16，边界处有分块和网络延迟误差。发生回撤、非长度终止或计数缺失时压测报错。
- 吞吐为窗口输出除以窗口秒数，提升为同 PP 动态吞吐除以固定组吞吐再减 1。比较脚本会核对题池顺序、协议与版本。建议交替运行顺序并重复多次以估计波动。

## 4. 调度和移植位置

每个位置的预测头读取草稿隐藏状态、沿实际采样路径得到的前驱交互特征、当前候选分布熵和前缀平均熵。对应维度为 4096 + 512 + 2。两份 [safetensors 权重](profiles/) 均含线性权重、偏置和熵归一化参数。输出为条件接受概率。第 $j$ 个草稿能贡献输出的概率由前缀连乘给出。

$$
s_{i,j}=\prod_{r=1}^{j}\hat p_{i,r}
$$

设当前有 $B$ 条请求，$K$ 包含每条请求的一个锚点，$T(K)$ 为可容纳 $K$ 的最小图档。对第 $N-2$ 轮仍属于同一请求的前缀概率降序排列，使用冻结的整轮耗时 $C$ 选择总量。新请求沿用上游的缺历史处理，位置分配使用第 $N$ 轮的实际候选。

$$
K^*=\underset{K}{\arg\max}\;\frac{B+\sum_{r=1}^{K-B}s^{(N-2)}_{(r)}}{C(B,T(K))}
$$

同图档内成本相同，前缀概率非负，只需比较该档最大可用位置数。选出预算后，按当前前缀概率跨请求分配 $K^*-B$ 个草稿。固定组跳过预测头和预算比较。

| 改动 | 代码入口 |
|---|---|
| 预测头、成本表展开和预算打分 | [dflash_profile.py](../../python/sglang/srt/speculative/dspark_components/dflash_profile.py) |
| 预测头接入与两轮流水线 | [dflash_worker_v2.py](../../python/sglang/srt/speculative/dflash_worker_v2.py)、[dspark_planner.py](../../python/sglang/srt/speculative/dspark_components/dspark_planner.py) |
| 草稿 PP 和实际提议分布 | [dflash.py](../../python/sglang/kernels/ops/speculative/dflash.py) |
| 图档捕获 | [decode_cuda_graph_runner.py](../../python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py) |
| 原生 Humming 权重准备和 EP 本地工作量 | [mxfp4.py](../../python/sglang/srt/layers/quantization/mxfp4.py)、[humming.py](../../python/sglang/srt/layers/moe/moe_runner/humming.py) |

草稿 PP 对已提交的输出历史和本轮已选前缀取并集，同一 token 只扣一次。拒绝采样使用扣分后实际抽样的 $q$。目标侧由 SGLang 的原生逐位置 penalty 和验证器处理。预测头只决定验证范围，不替代目标采样。

## 5. 换环境时重建成本表

[PP=0](profiles/pp0.json) 和 [PP=1.5](profiles/pp1_5.json) 各保存 128 个实测格，覆盖 $B\in\{1,8,16,32,48,64\}$ 和 38 个图档。中间并发只借用相同图档下最近的实测并发，等距时取较大者。服务期间不在线改价。

更换 GPU、TP/EP、专家后端、量化、图档、模型、PP、上下文分布或运行时版本后，先用独立开发负载重新确认相对代价。移植到本分支也建议重新计时。对每个实测并发和合法图档，固定该档执行稳态解码，记录完整一轮的墙钟毫秒数。每格独立采三轮，每轮至少三次有效观测。仅合并前两轮取中位数，第三轮留作核对。

[reprice.py](reprice.py) 读取已有测时记录，不启动 GPU 或自动采集。输入每行一条原始观测，`pass` 为 0、1 或 2，`graph_tokens` 是物理图档，`step_ms` 包含整个解码轮。以下为字段示例。

```json
{"pp":1.5,"batch":64,"graph_tokens":256,"pass":0,"step_ms":32.0}
```

```bash
python reprice.py profiles/pp1_5.json measurements.jsonl profiles/local15.json
python launch.py --target "$TARGET" --draft "$DRAFT" --mode dynamic --pp 1.5 \
    --profile profiles/local15.json
```

新表另存。配对的固定组也传相同的 `--profile`。表中保留原预测头，仅替换整轮时间。更换草稿模型、selector 或词表还需单独验证预测头的校准和接受率。
