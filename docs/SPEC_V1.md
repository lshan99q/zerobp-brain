# Project LivingBrain v1.1 — 工程规格书与战略计划书（直进《我的世界》云端永生版）

> **文档定位**：零外部驱动、运行时零反向传播、$O(1)$ 恒定显存、直接具身活在 24×7 持久化《我的世界》中的纯神经数字微脑架构与工程路线  
> **云端母体（24×7 在线）**：`Intel Xeon E5-2698B v3`（16 核 32 线程，Haswell-EP）+ `2 × NVIDIA Tesla V100-SXM2-16GB`（Volta `sm_70`，FP16/FP32 原生，**严禁依赖 `BF16` 与 `FlashAttention-2`**）  
> **本地终端（按需开机）**：强 CPU Windows 主机——负责随时打开只读脑电/梦境网页，以及随时启动本地 1080p《我的世界》客户端连入云端服务器，以真人身份与微脑同服共栖。

---

## 1. 第一性原理：红线、硬件真相与现实预期

### 1.1 五条不可妥协的架构红线

> [!IMPORTANT]
> 以下五条红线贯穿项目全周期，任何破坏红线的「脚本捷径」一律否决：
> 1. **零外部驱动工具**：禁止使用 cron、RAG、Prompt 调度器、行为树或 Mineflayer 语义脚本驱动思考与行动。
> 2. **运行时零全局反向传播**：微脑「出生」后全程运行于 `torch.no_grad()`，严禁调用 `loss.backward()` 或离线训练循环。
> 3. **$O(1)$ 恒定显存永恒运行**：彻底抛弃线性增长的 KV Cache；连续存活 1,000 万 tick 显存占用恒定不变。
> 4. **纯原始生物感官/肌肉口**：严禁通过 Mod 偷读坐标/方块 ID/实体列表 JSON；只采集原生像素帧缓冲、听觉频谱、本体感觉与血/饥/氧/光内感受，只输出底层鼠标转角与按键意愿。
> 5. **双 V100 `sm_70` 原生兼容与高稀疏低功耗**：全链路 FP16/FP32，充分利用 BDH 高稀疏正激活与误差死区压缩实际算力。

### 1.2 为什么单路 E5-2698B v3 + 双 V100 可以直接 24×7 跑真《我的世界》？

* **E5-2698B v3 的真实承载力**：虽然单核 IPC 不及现代消费级 CPU，但它拥有 **16 核 32 线程 + 40MB L3 缓存**。单人微脑 + 偶尔 1 位人类玩家联机，采用 **`Fabric 1.21.1 + Lithium`** 服务端并设置 `view-distance=6 / simulation-distance=5`，CPU 占用仅约 **1~2 核（总负载 ~10%）**。
* **消除最大 CPU 杀手（渲染）**：微脑身体客户端通过 **NVIDIA EGL / VirtualGL 绑定至第二张 V100（`cuda:1`）硬件渲染**，直接以 **`1280×720`（720p 宽屏）** 原生高清渲染（并保留动态分辨率头随时支持更高分辨率），经本地共享内存 / `127.0.0.1` 传输给大脑仅需 **~0.3ms**，几乎不吃 CPU！
* **零回合重置（告别 RL 模拟器束缚）**：相比 `MineRL / CraftGround` 等面向「几分钟就 Reset 一次的单人强化学习回合」的框架，采用**原生持久化 Fabric 1.21.1 服务端 + 轻量自研 `LivingBodyMod` 客户端**，能让微脑在同一张真实地图里连续生活数周、数月，且**你随时可以从本地电脑直接连进同一张地图站在它面前！**

### 1.3 现实能力边界（反「钻石镐幻想」声明）

> [!WARNING]
> 不要指望刚出生的新生儿微脑 3 天内靠零 BP 自己学会合成钻石镐杀末影龙（那是连人类幼童不看攻略都解不开的多步离散 UI 组合谜题）。
> 本项目直接进《我的世界》后，追求的是真实、可量化验证的**四级生物涌现**：
> **婴儿视动觉醒 → 本能求生与空间好奇探索 → 昼夜节律静默做梦巩固 → 与人类玩家同服共栖互动**。

---

## 2. 云端 24×7 永生拓扑与开源 DNA 抽魂矩阵

### 2.1 云端双卡 + 本地按需联机系统架构

```mermaid
flowchart TD
    subgraph CLOUD["云端 Linux 母体 (24x7 在线: E5-2698B v3 + 双 V100)"]
        MCS["持久化 Minecraft 1.21.1 服务端 (Fabric + Lithium, 20Hz, view-distance=6)"]
        BODY["微脑身体客户端 (无头 1280x720 + LivingBodyMod, 绑 V100 cuda:1)"]
        SOCK["本地共享内存/Socket 神经干 (127.0.0.1, 动态WxH帧上行 / 32B下行)"]

        subgraph BRAIN["LivingBrain 纯神经微脑 (V100 cuda:0, torch.no_grad(), O(1)显存)"]
            RET["视网膜前端 (可切: 原始像素 / 先天V1视觉编码器 + 帧差)"]
            ZL["快皮层 z_L (每 MC tick 跑 5 拍, 高频感知与微思考)"]
            ZH["慢皮层 z_H (每 MC tick 跑 1 拍, 长程思绪与空间语境)"]
            SIG["BDH Delta-Rule 快权重 sigma_t (在线瞬时记忆)"]
            SLOW["慢结构权重 W_slow (静默/黑夜重放缓慢巩固)"]
            MOD["第三因子调质 M(t) (预测误差 + 内感受痛觉 + 熵惊奇度)"]
            HOM["生物稳态安全阀 (k-WTA + 自适应阈值 + Oja 范数 + 死区)"]
        end

        MON["只读脑电与梦境 Web 服务 (:8088, 严禁回传控制指令)"]
    end

    subgraph LOCAL["本地 Windows 强 CPU (按需开机, 随时关机不影响云端活着)"]
        WEB["浏览器: 随时偷看自由能心电图 + 真实视野 vs 梦境画面"]
        USERMC["你的本地 1080p Minecraft 客户端: 随时进服与微脑面对面生活"]
    end

    MCS <--> BODY
    BODY -->|"5KB 原始感官包 (20Hz)"| SOCK
    SOCK --> RET
    RET --> ZL
    ZL <-->|"局部预测误差 & 自顶向下预测"| ZH
    ZL <--> SIG
    ZH <--> SIG
    SIG -.->|"低惊奇/夜间重放巩固"| SLOW
    ZL --> MOD
    ZH --> MOD
    MOD -->|"门控学习率与探索度"| SIG
    MOD -->|"局部三因子肌肉输出 (32B)"| SOCK
    SOCK --> BODY
    HOM -.-> ZL
    HOM -.-> ZH
    ZL -.->|"只读快照"| MON
    ZH -.->|"只读快照"| MON
    MOD -.->|"只读快照"| MON
    MON -.-> WEB
    USERMC <-->|"标准 MC 协议直连云端服"| MCS
```

### 2.2 开源 DNA 抽魂表（全 PyTorch + FP16/FP32，无重型依赖）

战略原则：**不拼装重型生态，仅从协议友好的纯 PyTorch 开源项目抽取各自 100~180 行核心机制，融合成 ~450 行统一微脑内核。**

| 开源基因来源 | 协议 / 语言 | 抽取的核心机制 | 面向双 V100 与本项目做的关键改造 |
| :--- | :--- | :--- | :--- |
| **[pathwaycom/bdh](https://github.com/pathwaycom/bdh)** (`bdh.py`, ~180 行) | MIT / PyTorch | `ReLU` 高维稀疏正激活皮层、跨层共享皮层权重、**无 Softmax 线性赫布注意力** | 将并行 `(QR @ KR^T) @ V` 改写为 **$O(1)$ 循环态惊奇度门控 Delta-Rule 快权重** $\sigma_t$，消除无限运行饱和。 |
| **[sapientinc/HRM](https://github.com/sapientinc/HRM)** (`hrm_act_v1.py`) | Apache-2.0 / PyTorch | **双时间尺度耦合循环态**（`z_H` 慢高层 + `z_L` 快底层）、内部停顿门控思想 | **彻底剔除其 `bfloat16` 与 FlashAttention**（V100 不兼容），底层块替换为上述 BDH 稀疏赫布块。 |
| **[Bogacz-Group/PredictiveCoding](https://github.com/Bogacz-Group/PredictiveCoding)** (`rec_pc_layer.py`, MCPC/TPC) | 开源 / PyTorch | **时间预测编码（TPC）**局部误差驰豫、**蒙特卡洛预测编码（MCPC）**随机噪声 | 去掉手动 `train/eval` 模式切换，常驻连续动力学，实现静默/黑夜自动进入做梦回放。 |
| **[SakanaAI/continuous-thought-machines](https://github.com/SakanaAI/continuous-thought-machines)** (`models/ctm.py`) | Apache-2.0 / PyTorch | 神经元时间同步度与**归一化熵置信度**（`compute_normalized_entropy`） | 直接用于调制第三因子神经调质 $M(t)$，困惑时拉高快权重学习率与探索度，熟悉时静息省电。 |

---

## 3. 纯神经数学内核与生物稳态规格

### 3.1 四大核心耦合方程

1. **双时间尺度稀疏皮层状态（BDH × HRM）**
   每 1 个 MC 物理刻（50ms），内部异步执行 $K_L=5$ 拍快思考与 1 拍慢思考；所有激活经自适应阈值 $\theta_l$ 与 Top-5% 侧抑制（`k-WTA`）：
   $$s_l(t) = \text{kWTA}\Big(\text{ReLU}\big(z_l(t)\, W_{\text{enc},l} - \theta_l(t)\big),\; \rho = 0.05\Big)$$

2. **$O(1)$ 恒定显存 Delta-Rule 赫布快权重**
   $$\hat{v}_t = \sigma_{t-1}\, k_t, \qquad \sigma_t = (1 - \alpha_t)\,\sigma_{t-1} + \eta_t \, M(t)\, (v_t - \hat{v}_t)\, k_t^\top$$
   显存严格恒定为 $O(H \cdot d_k \cdot d_v)$，只写入「预测之外的新信息」，且受惊奇度 $M(t)$ 门控。

3. **时空预测编码驰豫 + MCPC 随机噪声（持续思考与做梦）**
   $$\hat{x}_{\text{sens}}(t) = \phi\big(W_{L\to 0}^{\text{eff}}\, z_L(t)\big), \qquad \hat{z}_L(t) = \phi\big(W_{H\to L}^{\text{eff}}\, z_H(t) + R_L^{\text{eff}}\, z_L(t-1)\big)$$
   $$\varepsilon_0(t) = \Pi_0 \odot \big(x_{\text{sens}}(t) - \hat{x}_{\text{sens}}(t)\big), \qquad \varepsilon_L(t) = \Pi_L \odot \big(z_L(t) - \hat{z}_L(t)\big)$$
   $$z_L \leftarrow z_L + \frac{\Delta t}{\tau_L}\Big(-\varepsilon_L + W_{L\to 0}^{\text{eff}\top}(\varepsilon_0 \odot \phi'_0) + R_L^{\text{eff}\top}(\varepsilon_L \odot \phi'_L) + \sigma_{\text{noise}}\,\xi_L\Big)$$
   $$z_H \leftarrow z_H + \frac{\Delta t}{\tau_H}\Big(W_{H\to L}^{\text{eff}\top}(\varepsilon_L \odot \phi'_L) + R_H^{\text{eff}\top}(\varepsilon_H \odot \phi'_H) + \sigma_{\text{noise}}\,\xi_H\Big)$$
   当 MC 进入黑夜、微脑静止在暗处或感官输入变化趋近 0 时，循环连接 $R_L, R_H$ 与噪声 $\xi$ 自动推动状态在已记忆吸引子间自发游走，并通过 $\hat{x}_{\text{sens}}(t)$ 投射出实时「梦境画面」。

4. **三因子局部学习、慢巩固与主动推理原始肌肉驱动**
   * **惊奇度 / 神经调质 $M(t)$**：融合外部视觉预测误差 $F_{\text{ext}}$、内感受稳态偏离 $F_{\text{intero}} = \|x_{\text{intero}} - x_{\text{intero}}^*\|^2$（满血、饱腹、满氧）与内部熵 $\mathcal{H}_{\text{norm}}$：
     $$M(t) = \sigma\Big(\gamma_1(F_{\text{ext}} - \bar{F}_{\text{ext}}) + \gamma_2 F_{\text{intero}} + \gamma_3 \mathcal{H}_{\text{norm}}\Big)$$
   * **零外部 RL 的肌肉三因子学习**：肌肉动作带物理阻尼低通滤波与困惑度调制探索噪声；只要动作降低了内感受痛苦（$-\Delta F_{\text{intero}} > 0$）或获得适度可学习信息增益（好奇心 $\text{IG}$），就通过局部资格迹 $e_{\text{motor}}$ 更新肌肉突触：
     $$\Delta W_{\text{motor}} = \eta_{\text{motor}}\Big(-\Delta F_{\text{intero}}(t) + \beta_{\text{curio}}\cdot \text{IG}(t) - \lambda_a \|a_t\|^2\Big)\, e_{\text{motor}}(t)$$
     *(末项 $-\lambda_a \|a_t\|^2$ 模拟肌肉代谢能耗，防止原地无意义疯狂抽搐。)*

### 3.2 直进 3D 真 MC 的视网膜架构（高清无糊块 + 后续无痛热升级分辨率）

直接面对真实 3D 光影与方块纹理时，大脑前端视网膜采用**「动态分辨率输入 + 固定视神经纤维维度（`D_vis = 768`）」**的解耦设计，出生后大脑核心均严格 100% 零 BP 运行：

* **为什么后续可以随时扩大分辨率且不失忆？**
  在 `brain/retina.py` 中，无论 `LivingBodyMod` 传来的画面是 `256×144`、`640×360` 还是将来升级到 `1280×720` / `1080p`，空间滤波之后都会经 `AdaptiveAvgPool2d` 汇聚到**固定拓扑的视网膜空间网格（固定输出维度 `D_vis = 768`）**——每一根视神经纤维对应的物理方位和特征类型永远不变。将来调大渲染分辨率，相当于**给微脑戴上一副高清眼镜**，无需改网络形状、无需重新训练、**零记忆丢失**！
* **两种可切换模式（默认推荐 `v1_prewired`）**：
  * **`retina_mode = "v1_prewired"`（默认推荐，纯数学生物 V1 视神经）**：模拟哺乳动物出生时由 DNA 预焊好的初级视皮层（Hubel & Wiesel 诺贝尔奖经典模型）——用纯数学多尺度 **Gabor 朝向边缘滤波器 + 颜色拮抗通道（R-G / B-Y / 亮度）+ 相邻帧差运动通道**，在 V100 上约 **1–3ms** 即可将 `1280×720` 高清画面（中心 `192×192` 原生中央凹 + `128×72` 宽外周）压缩为 768 维清晰空间特征，**零第三方预训练黑盒、零语义作弊、出生第一天就看得清远处的你与地上的苹果**！
  * **`retina_mode = "raw"`（对照实验模式）**：跳过 Gabor 滤波，直接下采样像素 + 帧差铺平进入皮层，仅用于极客对比实验。

### 3.3 Day-1 强制内置的生物安全阀

1. **k-WTA Top-5% 侧抑制** + **Oja / 行 $L_2$ 范数硬裁剪**：杜绝赫布正反馈 `NaN` 癫痫。
2. **自适应发放阈值（Homeostatic Firing Rate Control）**：追踪每神经元滑动平均激活率 $\bar{r}_i$，过高调高阈值、过低调低阈值，杜绝神经元永久死亡。
3. **适应性疲劳（Neural Adaptation）**：同一群神经元连续持续满激活过久时增益自然衰减，防止陷入单调死循环。
4. **误差死区门控**：误差低于阈值 $\theta_{\text{dead}}$ 时跳过局部权重更新，真正节省算力。

---

## 4. 《我的世界》生物接口契约与「摇篮式」发育环境

### 4.1 `LivingBodyMod` 二进制神经干契约（MC 1.21.1，20Hz，动态分辨率）

| 方向 | 字段 | 形状与类型 | 物理含义 |
| :--- | :--- | :--- | :--- |
| **感官上行** | `frame_header` | `(W, H)` uint16 | 动态分辨率头（默认 **`1280×720` 720p**，后续可无痛热升至 `1080p`） |
| **感官上行** | `vision_fovea` | `[3, 192, 192]` uint8 | 从 720p 原图正中心无损裁剪的高清中央凹（文字牌、掉落物、皮肤清晰可见） |
| **感官上行** | `vision_periph` | `[3, 128, 72]` uint8 | 全视野 16:9 宽外周缩略图（空间余光与防侧面偷袭） |
| **感官上行** | `vision_delta` | `[1, 128, 72]` int8 | 帧差运动通道 $I_t - I_{t-1}$（瞬间捕获视野中移动实体） |
| **感官上行** | `audio_fft` | `[32]` fp16 | 32 频段环境声对数能量谱（WP-4 启用，初期置零） |
| **感官上行** | `proprio` | `[8]` fp32 | `[pitch_norm, dyaw, dpitch, vx, vy, vz, on_ground, in_water]` |
| **感官上行** | `intero` | `[4]` fp32 | `[health/20, hunger/20, air/10, light/15]`（基线 `[1, 1, 1, 0.7]`） |
| **肌肉下行** | `motor` | `[8]` fp32 | `[d_yaw, d_pitch, move_fb, move_lr, jump, sneak, attack, use]` |

### 4.2 真实 MC 内的三阶段「摇篮地图」发育策略

不在外部写控制脚本，而是像人类父母给婴儿布置安全的婴儿房一样，**通过调地图难度与环境要素引导自然发育**：
* **发育期 A（安全摇篮岛，前 24~72 小时）**：和平模式 / 关闭苦力怕，小岛上有草地、树、浅水潭、昼夜光照变化。核心目标是让微脑先学会 **3D 视动预测（转头=画面平移）、落水上浮、熟悉地形与黑夜静默做梦**。
* **发育期 B（温和野外，第 4~14 天）**：开启饥饿系统、散布可捡拾/可食用食物、局部安全边界危险（仙人掌/深水/火把照明区）。核心目标是观测**内感受自由能自发驱动的寻食、避痛与空间记忆**。
* **发育期 C（完整世界 + 真人联机共栖，长期）**：你随时从本地 Windows 登录云端服，走到它面前喂食、绕行、建庇护所，通过只读脑电面板 + 消融对照（对比 $\eta=0$ 脑）科学验证它是否真的记住并追随你。

---

## 5. 极速直进 MC 实施路线图（WP-0 ~ WP-4，零绕路、强门禁）

砍掉耗时数周的 2D/Craftium 过渡项目，只保留 **1–2 天自动化数学冒烟门禁（WP-1）** 确保微脑内核无 `NaN`/无死锁，随即**直接切入云端 24×7 真实《我的世界》**！

```mermaid
flowchart LR
    WP0["WP-0: 云端E5+V100摸底与环境就绪 (2天)"] --> WP1["WP-1: 450行LivingBrain内核+零BP冒烟门禁 (3~4天)"]
    WP1 --> WP2["WP-2: 云端24x7真MC服务端+LivingBodyMod直连 (1~2周)"]
    WP2 --> WP3["WP-3: 摇篮发育观测+真人联机共栖+只读脑电梦境屏 (2~4周)"]
    WP3 --> WP4["WP-4: V100 sm_70块稀疏CUDA引擎+听觉多模态扩展 (长期)"]
```

### WP-0：云端 E5-2698B v3 + 双 V100 环境摸底与开源验证（预计 2 天）
* **任务**：
  * 在云端复核 `sm_70` PyTorch 虚拟环境（FP16/FP32），拉取并单步跑通 `pathwaycom/bdh`；
  * 实测云端无头 OpenGL/EGL 在 V100 `cuda:1` 上渲染 `64×64` 帧的可用性（备选极低成本 `Xvfb` 软渲染 `64×64`）以及 Fabric + Lithium 单人空服在 E5-2698B v3 上的真实 CPU 占用率。
* **硬门禁**：
  * V100 `cuda:0` 跑通 BDH 前向无 `BF16/FlashAttn` 报错；云端 Fabric 1.21 服务端稳定 20 TPS 且 CPU 占用 < 25%。

### WP-1：`LivingBrain` 核心实现 + 自动化零 BP 冒烟验收（预计 3–4 天）
* **任务**：
  * 在本地强 CPU / 云端双同步编写 ~450 行纯 PyTorch 内核（`cortex_bdh.py`、`hierarchy_pc.py`、`homeostasis.py`、`active_motor.py`、`living_brain.py`）；
  * 编写 1 个极简命令行冒烟脚本 `benchmarks/smoke_living_brain.py`（用合成突变波形流验证纯神经闭环，不做复杂 2D 游戏）。
* **硬门禁（不通过严禁进 MC，防止进 3D 后盲调）**：
  1. 全程 `torch.no_grad()`（0 次 `.backward()`），规律突变后 **≤ 200 ticks 内预测误差回落 ≥ 60%**；
  2. 断输入 500 ticks 后自顶向下预测 $\hat{x}_0$ 呈现非退化自发轨迹（既不归零也不变白噪）；
  3. 云端 V100 连续跑 **$10^6$ ticks**：显存波动 **= 0 MB**、0 `NaN`、0 死神经元、稀疏率锁定 **4%~6%**、单 tick 耗时 **< 3ms**。

### WP-2：云端 24×7 真《我的世界》接入（`LivingBodyMod` + `cuda:0/1` 双卡协同，预计 1–2 周）
* **任务**：
  * 在云端部署 24×7 持久化 Fabric 1.21 服务端（配好「摇篮岛」存档）；
  * 编写极简 Fabric 客户端 Mod `LivingBodyMod`（~150–250 行 Java）：在 `cuda:1` 无头 `64×64` 运行，每 tick 经本地 `127.0.0.1` 二进制 Socket 交换 5 KB 感官包与 32 B 肌肉指令；
  * 实现视网膜双开关（`raw` 与 `v1_prewired`），部署只读脑电/梦境 Web 面板（`:8088`，零依赖 HTML/Canvas，供你本地浏览器随时访问）。
* **硬门禁**：
  1. 微脑在真 MC 世界里以 **20Hz 连续存活 ≥ 24 小时**，单 tick 端到端延迟 **< 35ms**，云端 E5 CPU 总负载 **< 40%**；
  2. 本地浏览器打开 `:8088` 能实时看到真实 `32×32` 视野、脑内预测/梦境画面 $\hat{x}_{\text{vis}}$ 及自由能波形；
  3. 你本地 Windows MC 客户端能直接连进云端服，亲眼看到微脑化身在世界里自主活动。

### WP-3：真实 MC 发育观测与真人共栖科学实验（预计 2–4 周）
* **任务**：
  * 依次推进「摇篮岛 → 温和野外 → 真人共栖」，录制同步脑电与画面日志；
  * 运行 **A/B 消融对照**（同样架构但冻结快权重 $\eta=0$ 的「失忆对照脑」），杜绝主观拟人幻觉。
* **硬门禁**：
  1. **视动觉醒**：连续转动视角时视觉预测误差比随机基线下降 **≥ 50%**；
  2. **内感受求生**：相比 $\eta=0$ 对照脑，落水上浮脱险率与长期平均健康/存活时长显著提升；
  3. **人机互动信号**：你走近/投喂/离开时，只读脑电面板能稳定复现「初见惊奇飙升 → 熟悉期误差回落 → 突然离开再起惊奇」的清晰特征波形，且黑夜静止时梦境屏出现白天高惊奇场景回放。

### WP-4：V100 `sm_70` 块稀疏 CUDA 皮层柱引擎 + 听觉多模态（长期演进）
* **任务**：
  * 发挥你在 Strata 的底层 C++/CUDA 实力，为 BDH 5% 稀疏激活与误差死区定制块稀疏 CUDA 核，将容量从 20M 推向 **100M+ 稀疏突触**；
  * 打通 `LivingBodyMod` 32 频段实时游戏音频 FFT 通道，尝试用声音/敲击节奏与微脑建立条件化听觉-动作互动。

---

## 6. 建议项目结构与风险防线

```text
living-brain/
├── docs/SPEC_V1.md                # 本规格书与每次实测验收记录
├── brain/                         # 纯神经内核（零外部世界依赖）
│   ├── config.py                  # 参数、时间常数、retina_mode 开关
│   ├── retina.py                  # raw 原始像素 / v1_prewired 先天视神经 + 帧差
│   ├── cortex_bdh.py              # BDH 稀疏皮层 + O(1) Delta-Rule 快权重
│   ├── hierarchy_pc.py            # z_H/z_L 双速预测编码 + MCPC 做梦噪声
│   ├── homeostasis.py             # k-WTA + 自适应阈值 + Oja 范数 + 死区
│   ├── active_motor.py            # 内感受自由能 + 三因子阻尼肌肉输出
│   └── living_brain.py            # 统一 step(SensoryPacket) -> MotorCommand
├── bridge/
│   ├── protocol.py                # 5KB 二进制感官包 / 32B 肌肉包编解码
│   └── fabric-living-body/        # ~200 行 Java Fabric 客户端 Mod（64x64 FBO 采集 + 底层输入注入）
├── monitor/                       # 只读脑电图与梦境 Web 面板 (:8088)
└── benchmarks/
    └── smoke_living_brain.py      # WP-1 自动化零 BP / 做梦 / 百万步稳态门禁
```

### 核心风险应对

| 风险项 | 应对预案 |
| :--- | :--- |
| **云端容器缺少 EGL 驱动导致 MC 无法绑 GPU 渲染** | 优先配置 `nvidia-egl` / VirtualGL 绑 `cuda:1`；若容器权限受限，回退 `Xvfb` + Mesa `llvmpipe` 仅渲染 **`64×64`**（4096 像素），16 核 E5 依然能轻松扛住 20 FPS。 |
| **直进 3D MC 后原始像素学习太慢** | 第一天即保留 `retina_mode = "v1_prewired"` 开关，用先天冻结 V1 特征 + 原始帧差跨过低层边缘滤波瓶颈，大脑主体依然 100% 零 BP。 |
| **局部学习发散或角色疯狂抽搐** | WP-1 强制锁死 `homeostasis.py` 百万步门禁；肌肉输出加低通物理阻尼与能耗惩罚 $-\lambda_a\|a_t\|^2$。 |
| **分不清是「真记住了」还是「巧合乱走」** | 所有行为验收强制对比 $\eta=0$ 失忆对照脑，并联合自由能波形与快权重变化率双盲检验。 |

---

## 7. 已锁定的立项基线（准备进入 WP-1 编码）

* **MC 版本**：`1.21.1`（Fabric + Lithium，24×7 云端 E5-2698B v3 持久化服务器）
* **视网膜默认配置**：`v1_prewired`（纯数学 Gabor 边缘 + 颜色拮抗 + 帧差）+ 动态分辨率协议（起步直接 **`1280×720` 720p** 渲染 + **`192×192`** 原生高清中央凹 + **`128×72`** 宽外周/帧差，固定视神经 `D_vis = 768`，后续仍可零失忆热升至 `1080p`）
* **下一步执行**：在 `C:\Users\lshan\.gemini\antigravity\scratch\living-brain` 搭建 **WP-1 完整 `LivingBrain` 纯 PyTorch 内核 + 零 BP 冒烟验收脚本** 并在本机强 CPU 跑绿，随后打包推上云端双 V100。
