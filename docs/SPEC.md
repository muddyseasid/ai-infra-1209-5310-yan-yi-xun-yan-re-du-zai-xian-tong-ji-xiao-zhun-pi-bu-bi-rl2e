# SPEC · 演艺巡演信息流精排与曲风打散开票倒计时重排规格契约

## 1. 7 子包有向无环图（DAG）

跨子包仅经 `contracts.py`、`service.py` 或 `__init__.py` 公开门面衔接：

1. 基础设施层：`core/tour_state_db.py`（SQLite WAL 事务存储）
2. 基础信号与策略层：`show_signal_builder`、`venue_quota_arbiter`、`fan_fatigue_tracker`
3. 精排与时效层：`ticket_cvr_scorer` -> `onsale_urgency_curve`
4. 约束重排与审计层：`genre_window_mixer` -> `tour_rank_chronicle`

## 2. 核心数学与不变量规范

- **Batch Invariance（批不变性）**：特征归一化严格采用配置固化的 `ReferenceSignalStats`，且填充槽位标记 `is_valid=False`，确保 `batch=1` 单条打分与混合长度填充批推理最大绝对误差 `< 1e-9`。
- **稳定 Logistic 与温度校准**：$p_{\text{cal}} = \sigma(\text{logit} / T)$ 采用分段 `exp` 保护避免 `±500` 溢出；当样本特征到分布质心欧氏距离超过 `ood_distance_threshold` 时置 `is_ood=True` 且校准置信度归零。
- **汉密尔顿最大余额配额**：设总槽位 $S$ 与层级权重 $w_i$，先取 $\lfloor S \cdot w_i / \sum w \rfloor$，余下槽位按小数部分降序分配，严格保证 $\sum_i q_i = S$。
- **开票倒计时有界提权**：$\Delta t = t_{\text{onsale}} - t_{\text{req}} \ge 0$ 时乘子为 $1 + (B_{\max}-1)\exp(-\min(700, \Delta t/\tau))$，在极端时间差下永不溢出。
- **滑动窗曲风打散**：任意长度为 $W$ 的连续展示窗口内，同一曲风场次不超过 `max_genre_in_window`；同一艺人全场不超过 `max_artist_per_feed`。
- **IPS 曝光纠偏**：位置检验概率 $p(\text{pos}) = \max(\text{floor}, \text{pos}^{-\eta})$，对低位曝光高转化场次按截断逆倾向权重放大恢复。

## 3. 乐观锁与异常原因码

| 原因码 | 触发条件 | 处置动作 |
|---|---|---|
| `OOD_REJECTED` | 场次特征偏离分布质心超出阈值 | 校准概率清零并在终排前置剔除 |
| `EMPTY_POSITIVE_CLASS` | 离线校准评测集正样本数为 0 | PR-AUC 安全返回 `0.0`，不发生除零 |
| `STALE_QUOTA_VERSION` | 配额提交 `expected_version` 过期 | WAL 事务回滚并返回 HTTP 409 |
| `STALE_FATIGUE_EPOCH` | 曝光写入 `expected_epoch` 过期 | WAL 事务回滚，拒绝覆盖新曝光窗 |
| `MASKED_PAD` | 混合批处理中的无效填充槽位 | 各层透传掩码并在终排阶段剔除 |
| `STALE_CALIBRATION_HEAD` | 校准版本发布的 `expected_head_version` 过期 | WAL 事务回滚，保持当前头版本不变（HTTP 409） |
| `WITHDRAWN_STATUS_EXCLUDED` | 撤场/取消场次的实单观察 | 持久化留痕但 `included=0`，永不进入重拟合统计 |
| `PADDING_SLOT_EXCLUDED` | 填充槽位观察 | 同上，校准统计完全忽略 |

## 4. 版本化城市校准与系统仲裁（跨城共用 vs 独立）

- **观察闸门**：仅 `ACTIVE / SOLD_OUT / POSTPONED` 场次的实单结果（raw logit + purchased）可进入校准观察；`PAD / WITHDRAWN / CANCELLED / RETRACTED` 一律 `included=0` 留痕。撤场支持追溯撤回（`retract_show`），撤回后该场次历史证据不再影响任何后续重拟合。
- **不可变版本与单调号**：每次发布在单个 WAL 事务内分配全局单调递增 `calibration_version`，并推进对应 scope（`__SHARED__` 或城市名）的头指针；版本配置与指标经 SHA-256 checksum 签名，可通过 verify 接口复算核对。
- **系统裁决规则**（顺序判定、确定性）：样本数 `< independent_min_samples` → `INSUFFICIENT_SAMPLE` 保留共用；正样本数 `< independent_min_positives` → `INSUFFICIENT_POSITIVES` 保留共用；本地 ECE 相对共用 ECE 增益 `< min_ece_relative_gain` → `NO_MATERIAL_CALIBRATION_GAIN` 保留共用；否则发布 `INDEPENDENT` 版本（`LOCAL_CALIBRATION_MATERIALIZED`）。小样本城市质心按 `sample_count / centroid_shrink_target` 向共用父质心收缩。
- **请求级口径钉选（Single-Caliber Pin）**：每个请求只解析一次校准快照并构造冻结评分器；评分、倒计时重排、曲风打散、场馆榜单、编年史全程复用同一 `calibration_version / checksum`，并发换版不影响在途请求。
- **流式分块推理**：`iter_scores(chunk_size)` 以生成器按块惰性打分，峰值内存 `O(chunk_size)` 而非 `O(batch)`；逐位数学与全量批处理完全一致。
- **同版批不变性**：同一校准版本下，候选场次任意乱序、任意切分块大小，单场 `calibrated_pcvr / is_ood / is_valid` 与单场推理逐位一致（容差 `< 1e-9`）。

## 5. 场馆榜单与编年史可核对性

- 场馆榜单从**同一请求**的校准分数与终排位聚合（有效非 OOD 的均值 pCVR、实单数、实单率、入榜数与最高位次、剩余座位），按 `实单数 desc, 均值 pCVR desc, 层级名` 确定性排序，携带所用 `calibration_version`。
- 编年史 payload 与 `rank_chronicles` 记录均纳入 `calibration_version / calibration_scope / calibration_checksum`；`/api/chronicles/verify` 从落盘 payload 重算 checksum，校准决策台账 `calibration_decisions` 同样签名留痕，形成可核对的榜单编年史。
