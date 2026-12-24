# 基元事件、速率模型与热力学

`rxnetgen.reaction` 将表面与体相基元转变抽象为经图拓扑校验的事件对象，兼顾正向演化应用与严格的微观可逆性。

## 基元事件体系

- **`Reaction`**：Langmuir–Hinshelwood 表面反应或体相扩散事件，关联反应物（`IS`）、过渡态（`TS`）与产物（`FS`）键图，并强制执行双向过渡态下山淬火以验证两端势阱连通性。
- **`ReactionER`**：Eley–Rideal 反应，直接耦合气相分子与表面吸附/活性位点，同时维持气相化学势细致平衡。
- **`Adsorption` / `ActivatedAdsorption` / `Desorption`**：开放体系气–固交换事件，将碰撞理论 Hertz–Knudsen 吸附速率（或活化吸附过渡态能垒）与 `IdealGasThermo` 脱附速率配对，使 $k_{\mathrm{ads}} / k_{\mathrm{des}}$ 在任意 $(T, P_i)$ 下严格满足热力学细致平衡。

## 对称陪集与多构象通道

- **$O(3)$ 宇称不变对称因子**：`reaction_automorphism_order` 与 `count_distinct_reaction_pathways` 从反应物与过渡态自同构群精确推导路径简并度，避免手性及镜像对映路径重复计数。
- **多构象竞争通道保留（`#p1`）**：当不同过渡态构象具有相同的反应物与产物键图时，`ReactionNetwork` 通过规范通道后缀同时保留竞争通道，而非静默覆盖。

## 指前因子模型与可选振动分析

通过 `event.check_frequency` 与 `event.prefactor_mode` 灵活权衡振动频率计算开销与速率精度：

| `prefactor_mode` | 行为说明 |
| --- | --- |
| `harmonic_tst`（默认） | 完整有限差分谐振过渡态理论配分函数比值（含零点能 ZPE 与振动熵）。 |
| `vineyard` | 经典谐振 Vineyard 频率乘积比，并集成 Truhlar 低频截断（`clamp`）连续修正，防止受阻平动/转动软模发散。 |
| `lazy_harmonic` | 将昂贵的 TS 与产物 Hessian 计算推迟到鞍点通过去重并确认为新事件之后执行。 |
| `fixed` | 采用常数 Arrhenius 指前因子 `event.default_prefactor`（默认 $10^{13}\,\text{s}^{-1}$）；配合 `event.check_frequency=false` 时仅以受力与最小本征模曲率检验极小与鞍点。 |

## 量子隧穿修正（`event.tunneling_mode`）

`compute_tunneling_kappa` 为轻原子转移（如 H/D 溢流、C–H 活化、O–H 断键）提供可选隧穿因子：

- `none`（默认）：经典极限 $\kappa(T) = 1$；
- `wigner`：二阶 Wigner 修正 $\kappa_{\mathrm{W}}(T) = 1 + \frac{1}{24}\left(\frac{h|\nu^\ddagger|}{k_B T}\right)^2$；
- `eckart`：基于正逆能垒与过渡态虚频 $|\nu^\ddagger|$ 的一维非对称 Eckart 势垒热平均数值积分。
