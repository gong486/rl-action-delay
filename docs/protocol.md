# 训练与评估记录

[项目主页](../README.md) · [按配置汇总](summary.csv) · [各训练种子](seeds.csv) · [配对对照](paired.csv)

## 数据来源

下表四份逐局记录共 10,960 行。整理时沿用已有的 94 份模型参数，重新运行了下列评估。原始训练过程只做了小规模入口测试，未重新完整训练。游戏与模拟器均由本地环境提供。

| 文件 | 组合 | 记录数 |
|:---|:---|---:|
| [evaluation.csv](../data/evaluation.csv) | 四个环境共 12 种配置 × 3 个训练种子 × 10 个开局 × 2 种执行方式 | 720 |
| [masked.csv](../data/masked.csv) | 两项连续控制任务 × 8 个训练种子 × 2 种历史特征 × 20 个开局 | 640 |
| [jitter.csv](../data/jitter.csv) | 两项任务 × 8 个训练种子 × 4 个策略 × 20 个开局 × 5 档延迟概率 | 6,400 |
| [blocks.csv](../data/blocks.csv) | HalfCheetah × 8 个训练种子 × 4 个策略 × 20 个开局 × 5 种区块长度 | 3,200 |

前两份数据与重新评估的逐行结果一致。逐步随机实验中，0% 和 100% 两端的 2,560 局也与原有固定延迟实验逐局核对过，回报和长度一致。这些端点在表中只计一次。

[选模记录](../data/checkpoints.csv) 包含 36 个初始模型、10 个追加种子的基础模型、48 个微调模型。`iteration` 是选中的轮次，`steps` 是整个训练结束时的交互步数。`evaluation.csv` 中的 `steps` 则对应选中检查点当时的交互步数。

### Pong 的两行策略对照

[另存的 80 局](../data/pong-actions.csv)来自早期的单独实验，不计入上表，本次整理只核对了原记录和三张策略表。`no_ball` 和 `bin9` 分别是 `center` 价值表第 0、9 行选中的动作列号，0 代表静止，2 代表下移。两列各取两个值，共四种组合，分别在 92001–92020 这 20 个开局上测试。其他行不变。这里比较的是这两行对留出开局得分的影响，无法据此解释全部延迟损失。

## 训练设置

主实验的训练种子是 11、23、37。每次在 60001–60005 共五个开局上根据原始回报选择模型，同分保留更早的检查点。测试开局是 90001–90010。选择默认配置时先比较各配置在三个训练种子上的最佳验证均分，Boxing 的 dense 因此保留，尽管它在测试时比 base 少 0.5 分。

- **Pong 和 Boxing** 使用 ALE v5 的 RAM 观测，执行一步指一次 `env.step`。SARSA 使用替换迹，λ 为 0.85，折扣率为 0.90，Pong 的 center 配置为 0.60。常规训练预算 32 万步，center 为 12 万步，均跑完当前回合后再判断是否停止。center 同时改了状态编码、奖励、折扣率和预算，不能把成绩变化单独归给其中一项。
- **HalfCheetah 和 Hopper** 使用[增广随机搜索](https://arxiv.org/abs/1803.07055)训练线性策略。每轮采 16 对正负方向，分别保留 16 对和 8 对。paired 让一对扰动从同一初始状态出发。HalfCheetah 共 180 轮，Hopper 常规配置 220 轮，speed 配置 140 轮。后者搜索时从回报中扣除 0.9 × 回合长度，验证和测试仍用环境原始分数。
- **一步延迟适应** 采用 HalfCheetah 的 paired 和 Hopper 的 speed 检查点，加入训练种子 41、53、67、79、97。冻结基础模型的观测归一化统计，从同一个线性权重出发，三组各微调 20 轮，每轮 8 对扰动，正负方向共用起点，每 5 轮在 61001–61005 上验证，包含第 0 轮。三个模型使用相同的方向采样流程，仅状态组把历史部分的扰动置零。轮数和候选数相同，Hopper 提前结束时实际交互步数会有差异。
- **历史输入消融** 将已训练的 memory 或 velocity 策略最后几列权重置零，当前状态权重照旧。memory 取上一条发出的动作，velocity 取上一时刻标准化后裁剪到 [−1, 1] 的关节速度，均从零初始化。该对照考察训练完成后的依赖程度。比较两种输入各自训练后的表现，应查看与 state 的配对差值。

## 延迟的定义

每一步先根据当前观测生成动作 `u[t]`。即时执行时使用 `u[t]`，延迟时使用 `u[t-1]`，首步缺失的上一条动作按零处理。历史始终记录发出的指令，策略看不到接下来的延迟安排。若延迟状态发生切换，动作可能重复或跳过。这与保证每条指令都会按顺序送达的通信队列有区别。

扩展实验共用开局 94001–94020。相同开局下各模型共享延迟序列。逐步随机实验对同一组均匀随机数分别使用 0%、10%、50%、90%、100% 阈值。分块实验把 1,000 步等分，随机选半数区块延迟，相邻两块允许取相同状态。长度 500 时只有一次切换，20 个开局中有 12 个先延迟、8 个先即时。长度 1 时的 500 个位置无放回抽取，与每一步独立掷硬币略有不同。

每个开局和条件只抽一条时序，不能把初态差异与延迟排列的方差完全拆开。区块长度变化时，切换频率、切换时刻以及连续执行的时长都会变。实验没有单独测量某一次重复或跳过对回报的贡献。

表中每个训练种子先对开局取平均，再跨种子汇总。`seed_sd` 是训练种子均值的样本标准差。配对表的 `positive` 统计左项高于右项的训练种子数，`loo_min` 和 `loo_max` 表示每次去掉一个训练种子后，剩余七个种子的平均差值范围。四种策略共享基础权重，32 组配对不能视作 32 次相互独立的训练。

## 从零运行

本次复测环境为 Windows、Python 3.13.7、CPU。分析入口只读取 CSV，训练和模拟器回放另需完整依赖。模型文件不在 Git 仓库中。建议使用新虚拟环境，在仓库根目录执行。快速验证时使用独立的 `outputs/quick`，同名训练目录已存在时会停止，避免覆盖已有模型。

```bash
python -m pip install -r requirements.txt
python run.py --mode train --env Hopper --variant speed --seed 11 --budget 1 --root outputs/quick
python run.py --env Hopper --variant speed --seed 11 --episodes 1 --root outputs/quick
python run.py --mode train --env Pong --variant center --seed 11 --budget 1000 --root outputs/quick
python run.py --env Pong --variant center --seed 11 --episodes 1 --root outputs/quick
```

完整训练涉及数千万步模拟。下面全部使用 `rerun/` 存放新模型，逐局记录写入 `outputs/new/`，不改动仓库的 `data/`。按机器资源调整进程数。浮点积分和重新训练可能产生差异。

```bash
python run.py --mode train --workers 4 --root rerun
python train_extra.py --workers 4 --root rerun
python expanded.py --train --workers 4 --root rerun
python run.py --mode study --workers 4 --root rerun --csv outputs/new/evaluation.csv
python masking.py --root rerun --out outputs/new/masked.csv
python jitter.py --root rerun --out outputs/new/jitter.csv
python blocks.py --root rerun --out outputs/new/blocks.csv
python verify.py --root rerun --replay outputs/new/jitter.csv --out outputs/new/checkpoints.csv
python report.py --data outputs/new --out outputs/report
```

`verify.py` 会核对训练曲线、所选轮次、参数有限性、固定延迟下的奖励分解和两份评估的端点。`report.py` 检查开局与训练种子配对、实际延迟步数和切换次数，再生成 CSV、图与离线网页。单元测试中的具体数值针对仓库随附的实验记录。
