# Why reuse a route? · 为什么复用操作路线

[English overview](../README.md) · [中文概览](../README.zh-CN.md) · [Six rounds / 六轮演示](lifecycle.md)

A second inventory can have identical file types and completely different bytes. Repeating the choice of hashing operation wastes a decision. Repeating the old hash would corrupt the inventory. V6 separates those two kinds of memory.

第二批文件即使类型相同，内容也可能全部改变。V6 记住的是选择哪种操作的经验。每一批仍然重新读取文件、计算摘要、核对结果并申请写入授权。

## One goal, three kinds of state · 一个目标，三类状态

~~~mermaid
flowchart TD
    G[Goal and revision / 目标与版本] --> W[Context window / 当前窗口]
    W --> S{Lookup / 匹配}
    K[(Catalog / 资产库)] --> S
    S -->|Hit / 命中| B[Bind current inputs / 绑定参数]
    S -->|Gap / 缺口| M[Selector / 选择操作]
    M --> B
    B --> E[Execute and verify / 执行核验]
    E -->|More work / 继续| W
    E -->|Draft ready / 草稿通过| A[Authorize once / 本次授权]
    A --> T[Write / 写入]
    T -->|Timeout / 超时| R[Reconcile / 对账]
    T --> F[Read back / 回读]
    R -->|Effect found / 已生效| F
    F --> D[Accept / 验收]
    D --> C[Extract and test / 提取与测试]
    C -->|Verified / 已验证| K
~~~

The diagram follows a successful inventory and one recovery branch. A failed check cannot authorize a write or promote a candidate. 图中展示成功路径和一次恢复分支。检查失败时不能据此授权写入或晋级资产。

| State / 状态 | Owner / 实现 | Lifetime / 生命周期 |
| --- | --- | --- |
| Goal / 目标 | [goals.py](../src/agent_loop/v6/goals.py) | A child returns evidence to its parent. 子目标交回证据，父目标仍需验收。 |
| Working memory / 工作记忆 | [context.py](../src/agent_loop/v6/context.py) | Append within a goal revision. Switch by handoff and retrieve archived detail on demand. 同一版本连续追加，切换时交接，压缩后可取回历史。 |
| Route / 操作路线 | [assets.py](../src/agent_loop/v6/assets.py) | Reopen across sessions and check compatibility at every lookup. 跨会话复用，每次查找都检查适用条件。 |

## What can change? · 哪些决策可以变化

**Selection.** The host supplies known operations, binds paths and versions, and checks effects. The selector handles uncovered profiles. In round three JSON adds one choice. TXT and CSV still incur real file reads. The [inventory adapter](../src/agent_loop/v6/inventory.py) defines the workload and acceptance criteria.

**选择。** 宿主定义可用操作、绑定路径与版本，并独立验收。第三轮新增 JSON 只需要一次选择。TXT 和 CSV 仍需读取。演示使用脚本选择器，不能据此推断模型能自主发明新工具。

**Trust.** Extract a candidate only from completed work. A separate fixture test permits reuse. Two distinct source samples make promotion possible with an explicit host decision. Even a stable route can fail a new environment or implementation check. Switching to B leaves the old records available for inspection.

**信任。** 完成后才能提取候选，隔离测试通过后才可复用。两个不同来源样本满足晋级条件，仍需宿主明确晋级。切换到 B 时，旧版本不再匹配，记录保留。稳定状态也不豁免兼容性检查。

**Recovery.** A timeout can mean the write succeeded and its acknowledgement was lost. Reopen the session and check the effect before considering another write. The [Flash ablation](../benchmarks/m5/FLASH.md) shortens verified history sent to the selector while retaining evidence for host checks.

**恢复。** 写入超时可能只是回执丢失。先重开会话核对结果，避免重复写入。Flash 消融只缩短传给选择器的已验证历史。60 文件任务从 3,847 降至 743 Token，耗时却从 1.159 增至 1.433 秒。一次配对只能说明这次恢复路径保持一致，无法估计罕见故障率。

## How to test the claim · 如何验证收益

Compare V6 Frozen and Learn within the same provider and receipt mode. Track calls alongside delivery and write counts. A lower call count caused by skipping a required output would be a failure. Compare full and compact receipts separately.

在同一模型、同一回执模式下比较 Frozen 与 Learn。两套模型的调用总数均从 13 降到 4，完整交付均为 5/5。再固定控制器比较回执压缩。五个场景来自同一任务族，跨模型耗时还受硬件和缓存影响。详见[本地数据](../benchmarks/m5/README.md)与[云端配对数据](../benchmarks/m5/FLASH.md)。
