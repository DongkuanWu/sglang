# H800 启动测时、自动选图和持续负载复测

## 扩图是否值得

**保留原自动规则为默认值。** 早期对 Marlin、FlashInfer CUTLASS 和 FlashInfer Humming、两种双侧 PP、持续 32 和 64 并发做了 12 组对照。自动选择 18–22 档，相对人工 38 档平均 +0.14%，12 组均达到人工吞吐的 99%。换机复用图档和价格时，11 组达到 99%。独立 indexed Humming 未纳入比较。

最新完成的扩图实验包含 6 份校准和 60 个 1,800 秒窗口，共 30 小时。下表取容量 80 的两种负载，单位为输出 token/s。四卡 H800，TP4、EP4，D16，采样温度 1，双侧 presence penalty 1.5。**数据来自移植前的实验，本分支尚待四卡复测。**

| 持续并发 | 后端 | F 固定 5 | C 原自动 | A 原生图 | E 扩图 | C 相对 F | E 相对 C |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | Marlin | 3,588.08 | 4,494.89 | 4,479.54 | 4,468.77 | +25.27% | −0.58% |
| 64 | FlashInfer CUTLASS | 4,004.45 | 5,084.36 | 5,114.55 | 5,018.94 | +26.97% | −1.29% |
| 64 | FlashInfer Humming | 3,444.78 | 4,723.77 | 4,696.59 | 4,691.11 | +37.13% | −0.69% |
| 80 | Marlin | 3,819.18 | 5,007.56 | 5,012.87 | 5,033.44 | +31.12% | +0.52% |
| 80 | FlashInfer CUTLASS | 4,216.19 | 5,615.59 | 5,673.35 | 5,690.49 | +33.19% | +1.33% |
| 80 | FlashInfer Humming | 3,594.47 | 5,205.43 | 5,219.01 | 5,194.21 | +44.82% | −0.22% |

[60 个窗口的输出、完整秒数、验证和接受长度、P95 与实际解码并发](profiles/sustained.csv) 还含持续 1、2、4、8 的数据。低并发引擎容量 64，未测 A。CSV 用 FlashInfer BF16 表示 CUTLASS W4A16，FlashInfer FP8 表示 FlashInfer Humming W4A8。最后一列仅对 E 统计实际解码满批时新增档的命中占比。平均长度按请求验证轮计算，排除锚和图填充。

- F 使用固定 5、人工图档和稠密后处理。C、A、E 共用含熵头、完整搜索和紧凑后处理，同后端同容量共享一次校准。C 在容量 80 时补上 1152、1280。低并发的 E 随负载切换图档，高并发 E 在原生与自动图档的并集上再加密。
- E 相对 F 在 18/18 组提高吞吐，差异包含整条动态路径。单看扩图，E 相对 C 仅 9/18 提高吞吐，4/18 同时降低完成请求 P95。低并发等权 +0.84%，高并发等权 −0.15%。例如持续 2 时，CUTLASS 提高 6.27%，FlashInfer Humming 下降 2.89%。
- 每窗重启服务，固定先后，独立分配，可能有节点和请求组合差异。P95 只统计窗口内完成请求。80 个持续客户端下，平均实际解码并发约 78.4。小幅差异仍需重复验证。

## 启动时自动扫描

进入本目录，按 [README](README.md) 配好目标模型适配包及 `TARGET`、`DRAFT`。准备独立的 `dev.jsonl`，每行形如 `{"input_ids":[42,138,7]}`。使用目标模型分词器，每题 1–8192 个有效 token，前 64 或 80 题互不重复。正式 `pool.jsonl` 要排除开发请求，每行包含 `input_ids` 和 `max_new_tokens`。扫描不训练预测头。

```bash
# 扫描后直接启动 HTTP。仅预览时追加 --dry-run
python launch.py --target "$TARGET" --draft "$DRAFT" --mode dynamic --pp 1.5 \
    --backend marlin --autotune dev.jsonl
```

`--autotune` 是显式开关，未指定时沿用参考表或缓存。每个测量阶段独占一个本地 Engine，释放后再启动下一阶段。最终服务只捕获选中图档。测量失败会阻止服务启动。

```mermaid
flowchart TD
    A["开发请求和当前硬件配置"] --> B["捕获原生图，按并发和物理图测整轮时间"]
    B --> C["按收益曲线和成本跳变提出对齐候选"]
    C --> D["新引擎联合捕获原生图和候选图，再测三轮"]
    D --> E["前两轮定价和选图，第三轮仅诊断"]
    E --> F["同一物理图按并发插值，冻结成本表"]
    F --> G["最终引擎只捕获选中的图，开放 HTTP"]
    G --> H["用 N−2 轮预测选预算，本轮分配草稿位置"]
```

1. [启动器](launch.py) 把模型、TP/EP、后端、精度与 PP 传给[测量进程](sweep.py)。扫描采用动态紧凑路径，开发请求忽略 EOS。每波排空并刷新缓存后换并发。
2. 设活跃请求数为 $B$，总预算 $K$ 含每请求一个锚，物理图容量为 $T$。从能容纳 $B$ 个锚的最小档测至首次覆盖 $16B$ 的档。强制草稿预算为 $\min(T,16B)-B$，按当前置信度分配。四个 rank 分别检查实际图、批大小、紧凑路径和顺序。
3. [测时器](../../python/sglang/srt/speculative/dspark_components/dflash_sweep.py) 先跑 32 个满批热身步，再用三轮不同的确定性乱序访问各档。每次连跑 5 步，丢弃切档首步。取前向流相邻解码起点的 CUDA Event 差值，以 rank 0 为参考，波末一次同步。覆盖草稿、验证、采样及流上等待，排除预填和建图。历史实验按原引擎的轮次边界计时，两种计时实现需独立验速。
4. 条件接受概率 $p_{ij}$ 连乘得到 $s_{ij}=\prod_{k=1}^{j}p_{ik}$。将所有请求的 $s_{ij}$ 降序排为 $s_{(r)}$，预计产出为 $Y_B(K)=B+\sum_{r=1}^{K-B}s_{(r)}$。前两轮的 8 个时间样本取中位数给出 $c(B,T)$，比较 $Y_B(K)/c(B,T)$。第三轮仅留出验证。
5. 同一 $T$ 在实测并发之间线性插值，边界外取最近实测点。没有任何该图的测量则拒绝定价。服务成本冻结，收益随请求变化。初次运行无需手写 profile JSON，扫描后生成临时配置供各进程读取。

| 参数 | 用途 |
|---|---|
| `--autotune dev.jsonl` | 默认 classic，容量 64。[第一阶段](autotune.py) 测原生 20 档，提出至多 16 个候选。第二阶段实测并集，保留各行末档，剪枝后按增益补档。 |
| `--capacity 80` | classic 在上述两阶段后追加 1152、1280 和高并发对照档，第三个引擎统一测价。支持 `auto`、`native`、`expanded64`、`expanded80`，后两个名称对应同一套图。 |
| `--menu expanded1` | classic 容量 64，增加低并发联合测价阶段。重放时可切换 `auto` 或 `expanded1`、`expanded2`、`expanded4`、`expanded8`。 |
| `--selector cross` | 试验性 1–80 共用图档规则，容量 80，两个引擎完成原生探测和联合测量。 |
| `--save-scan FILE` | 另存各阶段测时与累计收益曲线，供 `--scan FILE` 离线重选。留在本地，避免公开开发数据。 |
| `--export-profile FILE` | 导出并退出。`--profile FILE` 可跳过扫描直接服务。文件引用本机预测头路径，迁移时需核对。 |

历史 classic 两阶段作业用时 **35 分 40 秒至 46 分 12 秒**，含加载和建图。历史扩图联合测量为 10 分 14 秒至 16 分 21 秒，计入引擎准备和收尾后的作业墙钟为 16 分 25 秒至 25 分 27 秒。这些时间只供规划。建议部署时同配置校准一次，业务重启加载缓存。更换 GPU、TP/EP、后端、精度、模型、PP、图档、运行时或上下文分布后重新评估。

## 试验中的统一 80 容量方案

[交叉测时选择器](cross_select.py) 在并发 1、2、3、4、5、6、8、16、24、32、64、80 上采样，留出 13、37、73。用 22 个原生档生成最多 24 个候选。小批量在 $16B$ 的三分之一、二分之一和三分之二附近取对齐值，其余按效率峰值和成本跳变补档。对照独有的图在候选确定后才加入计时池。

- 在前两轮合并定价之外，再用第一轮定价、第二轮评价，然后交换。每个并发取三种增益的最小值。等权平均至少 +0.015% 或单点至少 +0.2%，且任一点损失不超过 0.05%，才加档。保留满宽端点。剪枝单点损失上限为 0.005%，累计上限为 0.05%。
- 第三轮报告按已冻结价格选档后的预期 token/ms，仅供开发诊断。该方案的正式对照尚无已验收吞吐。
- 四个动态组为 A 原生 `native`、B 旧自动 `prior`、C 高并发扩图 `expanded80`、D 新自动 `auto`。B、C 分别对应上表的 C、E。历史对照只对双侧 PP=1.5 的 `marlin`、`cutlass`、`flashinfer` 开放。`humming` 指独立 indexed 后端，支持独立测量及原生对照。

```bash
# Bash。各输出文件必须尚不存在。只测一次，从同一批计时生成四套配置
common=(--target "$TARGET" --draft "$DRAFT" --mode dynamic --backend marlin --pp 1.5)
python launch.py "${common[@]}" --autotune dev.jsonl --selector cross \
    --save-scan dev80.json --export-profile auto.json
for m in native prior expanded80; do
    python launch.py "${common[@]}" --scan dev80.json --menu "$m" --export-profile "$m.json"
done

# 分别使用 auto.json、native.json、prior.json、expanded80.json，逐组关闭再切换
python launch.py "${common[@]}" --profile auto.json
```

在同机另一终端压测。以下命令以新自动组为例，其他组更换服务配置和输出文件名。每个正式窗口独立启动。吞吐按客户端收到的流式增量计算，窗口边界可能有少量缓冲差异。

```bash
python continuous.py pool.jsonl --mode dynamic --pp 1.5 --wave --load-interval 1 > auto-wave.json
python continuous.py pool.jsonl --mode dynamic --pp 1.5 --concurrency 73 --load-interval 1 > auto-73.json
# 配对组结束后，先传基准文件
python compare.py --menus prior-wave.json auto-wave.json
```

`--wave` 预热 180 秒后，每段 120 秒，目标依次为 **8 → 32 → 73 → 80 → 37 → 13 → 4 → 1 → 2 → 16 → 64 → 80 → 13 → 37 → 8**。升载即补，降载等已有请求完成。所有过渡计入 1,800 秒，全程不换表或重启。`segments` 记录每段返回量、吞吐和实际平均客户端数，`full_client_fraction` 为达到当段目标的时间比例。稳态和留出并发另测。自然结束排空采用另一项协议。

比较固定 5 时，同一导出配置依次启动 `--mode fixed5` 和 `--mode dynamic`，压测客户端模式随之切换，执行 `python compare.py fixed.json dynamic.json`。这样控制了图档，和历史 F 使用人工图档的口径有差异。
