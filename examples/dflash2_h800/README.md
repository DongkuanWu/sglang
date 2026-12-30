# DFlash2 + DSpark 在 H800 上的动态验证长度

这组实验比较两种验证策略。两组均由 DFlash2 生成一个宽度为 16 的块（1 个锚点和 15 个草稿），目标模型默认使用独立 Humming W4A8，可切换至 Marlin、FlashInfer Humming 或 FlashInfer CUTLASS。固定组每条请求验证前 5 个草稿。动态组根据预测的接受概率和离线实测耗时选择总预算，再把验证位置分给各请求。配置文件默认关闭，普通 SGLang 启动命令无需改动。

**最新结果（2026-12-30）**　容量 80、PP=1.5/1.5 下，交叉测时自动选图在 3 个涨落负载和 9 个留出并发场景中，全部达到人工扩图吞吐的 99%。持续 4、8 并发和自然排空仍有损失。保留 `classic` 为默认选择器，按需用 `--selector cross`。见[实验协议与结果](AUTOTUNE.md)和[156 条测量记录](profiles/autotune80.csv)。

**启动时自动扫描**　在本目录运行。先按第 2 节准备模型环境及独立开发输入。

```bash
python launch.py --target "$TARGET" --draft "$DRAFT" --mode dynamic --pp 1.5 \
    --backend marlin --autotune dev.jsonl --selector cross
```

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

本分支动态组默认对有效目标行做紧凑后处理，固定组默认采用稠密后处理。两组均使用新版 SGLang penalty pool 和验证器。内核版本、采样实现和流式计数边界有差异，**尚未在本分支复测表中吞吐**。

### 1.1 自动选图能否替代人工选图

在同机独立测量的 Marlin、CUTLASS 和 FlashInfer Humming 上，按两种 PP、持续 32 和 64 并发得到 12 个场景。自动选择 18–22 档，12/12 达到人工 38 档吞吐的 99% 以上。按场景等权，自动相对人工在 32 并发下为 +0.54%，64 并发下为 −0.27%，合计 +0.14%。相对原生 20 档动态搜索，合计为 −0.06%。换机直接复用图档和成本后，11/12 达到 99%。

自动选图能省去手工维护图档。每轮选择总预算仍需要比较各图档的整轮耗时。扫描数据可再生成这些成本，长期保存每份运行时 JSON 是可选的。独立 indexed Humming 没有纳入这 12 组，仓库保留其人工参考表。第 5 节介绍如何用本机扫描替换参考值。

后续扩图覆盖持续 1、2、4、8、64、80 并发。扩图相对固定 5 在 18/18 组提升吞吐，相对原自动方案为 9/18，只有 4/18 同时降低完成请求 P95。持续 64 时三种后端均下降 0.58%–1.29%。因此保留原自动选图规则，扩图和交叉测时均显式启用。

本轮把同一套图档用于实际并发 1–80。三种后端均逐轮动态选预算。涨落吞吐按 15 段合计输出除以完整 1,800 秒，含所有过渡。增幅分母为同后端的人工扩图，单位为 token/s。

| 目标后端 | 原生图 | 上一版自动 | 人工扩图 | 本轮自动 | 相对人工 | 人工 → 本轮图档数 |
|---|---:|---:|---:|---:|---:|---:|
| Marlin W4A16 | 2,703.16 | 2,669.50 | 2,711.94 | 2,698.68 | −0.49% | 36 → 19 |
| FlashInfer Humming W4A8 | 2,777.65 | 2,861.34 | 2,772.73 | 2,810.43 | +1.36% | 36 → 20 |
| FlashInfer CUTLASS W4A16 | 2,937.49 | 2,993.88 | 2,945.75 | 2,998.98 | +1.81% | 38 → 21 |

本轮没有固定 5 或独立 indexed Humming 对照。每组各跑一次，节点、采样轨迹和降载时未完成的请求均可能影响结果。表中数据来自原实验引擎。

### 1.2 两条 Humming 路径

| 启动器 `--backend` | 目标模型执行方式 | 随附参考图档 |
|---|---|---|
| `humming`（默认） | 复用 SGLang Humming runner，调用 humming-kernels 的 indexed W4A8，按 EP 本地预计路由量选核 | 独立 Humming 人工 38 档 |
| `flashinfer` | `flashinfer_mxfp4` 的 FP8 激活路径，由 FlashInfer 选择 MoE 实现及内核 | FlashInfer 历史自动或人工档 |
| `marlin` | MXFP4 Marlin W4A16，默认使用全局专家数估算工作量 | Marlin 历史自动或人工档 |
| `cutlass` | `flashinfer_mxfp4` 的 BF16 激活路径，W4A16 | 容量 80 实测配置或本机扫描 |

目标检查点已打包 MXFP4 专家权重及每 32 个权重的 E8M0 缩放。上游 Humming 适配器原有入口接收 FP8 权重再转换，本分支在同一个 `Mxfp4HummingMoEMethod` 中增加直接读取已量化权重的入口。两种输入共享 Humming 的准备和执行接口。`--speculative-moe-runner-backend` 是草稿侧选项，与表中的目标侧选项分开。

旧版 FlashInfer 0.6.18 的 Humming 路径也使用 W4A8。持续 64、双侧 PP=0 时，动态组只改 240 和 256 两个高频图档的选核，吞吐从 5,189.00 升到 6,322.51 token/s（+21.84%）。另一次同机固定 5 实验，FlashInfer 默认和换核后分别为 4,106.37 和 5,651.15，独立 Humming 为 5,560.57 token/s。可见旧版选核能解释大部分差距。这里保留新版 FlashInfer 自己的派发逻辑，未硬编码旧内核编号。复测时需核对实际命中的内核。

### 1.3 Marlin 和紧凑后处理

以下为旧服务的 H800 四卡、PP=0、持续 64、人工 38 档消融。每种实现按正反序各测一次，每次 900 秒。吞吐按总输出除总时间，增幅按两次配对相对变化等权。

| `--marlin-mode` | 归约与工作量估计 | 固定 5 token/s | 较上一步 | 动态 token/s | 较上一步 |
|---|---|---:|---:|---:|---:|
| `local` | D72，用 EP 本地专家数估算 | 3,825.81 | — | 4,373.58 | — |
| `global` | D288，用全局专家数估算 | 4,346.37 | +13.61% | 5,069.74 | +15.92% |
| `k_aligned` | D288，额外将工作条带对齐完整 K 维归约 | 4,212.02 | −3.09% | 5,012.45 | −1.13% |

上游已具备全局专家数估算，默认沿用。切换估计口径不会改变 EP4 真实的每卡 72 个专家。K 对齐仅供消融。复测时给两组都加 `--backend marlin --graphs manual` 和相同的 `--marlin-mode`。

紧凑后处理按每条请求的有效行偏移，从目标模型输出直接执行逐位置惩罚和拒绝采样，避免把短前缀的目标 logits 扩回 16 行。草稿提议分布保留 D16 布局。历史六组动态对照全部提高，平均 +7.47%。需要单独比较调度算法时，两组显式指定相同的 `--postprocess dense` 或 `--postprocess packed`。当前紧凑实现覆盖普通 T=1 全分布采样，遇到返回 logprob、贪心、截断采样等不支持的条件时沿用稠密路径。压测中的 `packed_requested` 只记录开关。

## 2. 环境与输入

### 2.1 B1 预测头权重

**本轮双侧 PP=1.5，使用第二行。** 下列 B1 文件是训练导出的预测头。仓库中的 safetensors 已包含对应参数，在其他机器上无须挂载 B1 目录。

| 双侧 PP | B1 预测头源文件（Marlin） | 启动器随 `--pp` 加载 |
|---|---|---|
| 0/0 | `/work/projects/polyullm/dongkuan/flow18-20261217/dk-f53bmn0ce/tiny.json` | [pp0.safetensors](profiles/pp0.safetensors) |
| 1.5/1.5 | `/work/projects/polyullm/dongkuan/flow18-20261217/dk-f53bmn1ce/tiny.json` | [pp1_5.safetensors](profiles/pp1_5.safetensors) |

同一父目录下，FlashInfer Humming 的两个子目录依次为 `dk-f53bhn0ce`、`dk-f53bhn1ce`，FlashInfer CUTLASS 为 `dk-f53bcn0ce`、`dk-f53bcn1ce`，文件名均为 `tiny.json`。三个后端在同一 PP 下共用相同预测头，整轮成本须按后端分别测量。

读取 `scratch.weight`（4,610 维）、`scratch.bias` 和 `normalization.mean/std`。最后两维是当前位置的熵和截至当前位置的平均熵。两份导出头的四个 FP32 张量均已逐项核对。`--draft` 指向 DFlash2 模型目录，`--profile` 读取包含图档和成本的服务配置，请勿传入 `tiny.json`。

### 2.2 运行环境与题池

| 项目 | 原实验 | 本分支 |
|---|---|---|
| 硬件 | H800 × 4，SM90，驱动 580.105.08 | 同型四卡，使用兼容所安装 CUDA 的驱动 |
| 软件 | CUDA 13.0，PyTorch 2.13.0+cu130，FlashInfer Python/cubin 0.6.18、JIT cache 0.6.18+cu130，humming-kernels 0.1.12，sgl-deep-gemm 0.2.0 | 以 [python/pyproject.toml](../../python/pyproject.toml) 为准，PyTorch 2.15.0、FlashInfer 0.7.8、humming-kernels 0.1.18、sgl-deep-gemm 0.3.0、Transformers 5.19.0 |
| 目标 | MOPD14.3 iter64，InfixV1ForCausalLM，42 层，隐藏维 4096，词表 129280 | 需提供兼容的 SGLang 模型适配包、模型配置和权重 |
| 专家 | 288 个，top-13，EP4 每卡 72 个，FFN 1408，MXFP4 g32 | gate/up 分开存放，E2M1 低位优先，uint8 E8M0 缩放，FP8 E4M3 激活，BF16 输出 |
| 草稿 | DFlash2 step60000，D16，未移位，top-16 selector，投影秩 512 | 相同草稿模型与词表，selector 投影不量化 |
| 服务 | T=1，top-p=1，开发测时种子 6234，正式种子 7234，96K 上下文，不限制总预算为固定值 | 按后端和扫描结果捕获 CUDA Graph，容量 64 或 80，KV 上限 1,835,008，预填补位阈值 4 |

本次移植基于上游 `31109cea80afc51b8e67848dee8cd29bf21873ca`。原实验用单节点 4 GPU、32 CPU 和 256 GB 内存，`mem_fraction_static=0.75`，注意力后端 FA3。运行前后用 [environment.py](environment.py) 记录依赖与可见 GPU，核对四张卡、版本和运行参数。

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
python environment.py > runtime.json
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
| `--mode fixed5 --pp 0` | `python continuous.py pool.jsonl --mode fixed5 --pp 0 --load-interval 1 > fixed0.json` |
| `--mode dynamic --pp 0` | `python continuous.py pool.jsonl --mode dynamic --pp 0 --load-interval 1 > dynamic0.json` |
| `--mode fixed5 --pp 1.5` | `python continuous.py pool.jsonl --mode fixed5 --pp 1.5 --load-interval 1 > fixed15.json` |
| `--mode dynamic --pp 1.5` | `python continuous.py pool.jsonl --mode dynamic --pp 1.5 --load-interval 1 > dynamic15.json` |

```bash
python compare.py fixed0.json dynamic0.json
python compare.py fixed15.json dynamic15.json
```

- 64 个客户端槽共享一个有序循环队列，完成即补。忽略 EOS，按每题上限结束。实际解码批大小可低于 64。可用 `--concurrency 32` 在相同服务上测持续 32。配对时固定并发。容量 80 时支持 `--concurrency 80` 或 `--wave`，详见[变并发对照](AUTOTUNE.md)。
- `avg_concurrency` 和 `full_client_fraction` 分别是按时间加权的客户端平均并发、客户端满载时间占比。`--load-interval 1` 在正式窗口每秒读取一次 `/v1/loads`，`avg_running`、`avg_waiting` 和 `running_histogram` 分别反映调度器运行数均值、排队数均值和运行数分布。这些是定时快照，无法给出逐轮精确解码批大小。默认不采样，比较两组时保持相同采样频率。
- 两组都在服务所在机器上压测。`--concurrency 64 --warmup 180 --seconds 1800 --tail 30` 为脚本默认参数。可用 [continuous.py](continuous.py) 和 [compare.py](compare.py) 生成和比对窗口。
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
| Marlin 专家规模与归约 | [fused_marlin_moe.py](../../python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py)、[marlin_template.h](../../python/sglang/kernels/jit/csrc/gemm/marlin_moe/marlin_template.h) |
| 紧凑目标行及拒绝采样 | [dspark_verify.py](../../python/sglang/srt/speculative/dspark_components/dspark_verify.py)、[reject_sampling.py](../../python/sglang/kernels/ops/speculative/reject_sampling.py) |
| 原生 Humming 权重准备和 EP 本地工作量 | [mxfp4_humming_moe.py](../../python/sglang/srt/layers/quantization/mxfp4_humming_moe.py)、[humming.py](../../python/sglang/srt/layers/moe/moe_runner/humming.py) |

草稿 PP 对已提交的输出历史和本轮已选前缀取并集，同一 token 只扣一次。拒绝采样使用扣分后实际抽样的 $q$。目标侧由 SGLang 的原生逐位置 penalty 和验证器处理。预测头只决定验证范围，不替代目标采样。

## 5. 换环境时重建成本表

### 5.1 启动扫描、参考表和缓存

- `--graphs measured80 --menu auto` 直接复用[容量 80 的开发测时](profiles/measured80.csv)。限 PP=1.5、Marlin global、FlashInfer FP8 或 BF16。可切换 `native`、`prior`、`expanded80`。使用 `--export-profile` 可导出单套服务配置。换环境先在本机扫描核对。

- `--autotune dev.jsonl` 在服务监听前完成本机 GPU 测时和选图，无需现成 profile。默认 64 容量，`--capacity 80` 支持 80。`--selector cross` 试验跨轮稳健性。测时涉及多次引擎加载，线上建议预先导出缓存。见[完整方法](AUTOTUNE.md)。

- `--graphs manual` 读取人工 38 档。独立 Humming 默认使用 [PP=0](profiles/pp0.json) 或 [PP=1.5](profiles/pp1_5.json)，各有 128 个实测格。人工表在同图档内使用最近的实测并发，等距取较大值。
- `--graphs tuned` 使用 [reference.csv](profiles/reference.csv) 中已选好的图档和成本，是 Marlin、FlashInfer 的默认值。文件还含两者的人工参考表，`both` 表示历史人工表由两种 PP 共用。自动表按后端、PP 分开，同一物理图档内对并发做线性插值，超出实测范围取最近端点。服务过程中不在线改价。
- `--scan` 调用 [autotune.py](autotune.py)，读取已有开发扫描，重新选图并定价。任何后端都可用。可用 `--autotune dev.jsonl --save-scan local.json` 生成原始扫描。独立 Humming 需传自己的扫描，不能借用 FlashInfer 的历史自动表。
- 使用扫描或 CSV 时，启动器创建供多进程共享的临时 profile，正常退出后清理。`--dry-run` 打印的临时路径只适合查参数。若需日后直接复用，可用 `--export-profile` 单独导出，再用 `--profile` 读取。导出文件引用当地预测头的路径。每对服务保持同一组扫描或同一份导出结果。

```bash
# 使用历史 Marlin 自动档，无需提前生成 JSON
python launch.py --target "$TARGET" --draft "$DRAFT" --mode dynamic --pp 0 \
    --backend marlin --graphs tuned

# 独立 Humming 使用自己的扫描。加 --export-profile 时只生成文件，不启动服务
python launch.py --target "$TARGET" --draft "$DRAFT" --mode dynamic --pp 0 \
    --backend humming --scan native-sweep.json --export-profile local0.json
python launch.py --target "$TARGET" --draft "$DRAFT" --mode dynamic --pp 0 \
    --backend humming --profile local0.json
```

### 5.2 扫描数据约定

默认 classic 两阶段使用独立开发请求，按 `1, 2, 5, 11, 21, 32, 43, 53, 64` 个活跃请求采集。物理图档由原生 20 档及实测的细分候选组成。每行从能容纳锚点的最小档开始，测至第一档可覆盖 $16B$ 为止。保留各行原生末档，细分候选不能改变该末档。

| JSON 字段 | 含义 |
|---|---|
| `backend`、`pp` | 后端为 `marlin`、`flashinfer_mxfp4` 或 `humming`，PP 为数值 0 或 1.5 |
| `cost[str(B)][str(T)]["ms"]` | 三次测量各一个毫秒数组，每次至少三个有效样本。$T$ 为物理图档 |
| `curves[str(B)]` | 三次采集各为多条轮级曲线。每条长度为 $15B+1$，首项为 $B$，随后依次累加从大到小的草稿前缀存活概率 |

前两次测时合并取中位数，按并发等权比较各轮最佳预期产出与耗时之比。先剪掉低价值原生档，再加入有实测收益的细分档。第三次仅诊断误差，不参与选档定价。正式题池不参与扫描。六份历史基础扫描均复现候选和最终图档，六份扩图扫描复现 27 套对照菜单。

### 5.3 保留图档，仅重测成本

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
