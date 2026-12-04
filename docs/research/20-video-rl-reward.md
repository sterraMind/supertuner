# 调研 20：视频扩散模型后训练中的奖励反馈与 SuperTuner 离线验证方案

> 文档版本 v1.0　作者 rl-research（Librarian）　日期 2026-12-04
> 任务来源：Agent lead 委派，Timeline tree=tree-7acec6fd94b4f7e8，tasks=video-rl。
> 范围：本轮只写本文件，不改代码，不跑 GPU 训练，不启动新的训练任务。
> 标注约定：「已查实」表示本轮用 crawl4ai 打开了一手页面并读到原文；「未查实」表示只找到转述、只看到链接、或本轮没有打开页面，结论属于推断，不能直接当依据。

## 1 结论摘要

第一，视频扩散模型的后训练奖励反馈分成两条路线。一条是可微奖励直接回传，代表方法是 ReFL、PRFL、VELR、Diffusion-DRF；另一条是黑盒采样反馈，代表方法是 GRPO 系、DPO 系、可验证奖励与 Best-of-N。VBench 6 维与 CLIPScore 都适合放在黑盒采样反馈这一边，因为 VBench 的输入是 mp4 文件，打分模型是冻结的，官方没有给出对生成过程可导的接口；CLIPScore 的图像编码器虽然对像素可导，但必须经过 VAE 解码，而且它只测画面与文本的匹配，不含时间信息。

第二，SuperTuner 现在就能做奖励离线验证，不需要新 GPU 训练。已有的 13 条冻结 prompt、M1 到 M6 以及 F1 到 F3 的渲染 mp4、CLIP 评分脚本和 product 上的 VBench 6 维环境已经够用。本方案取 12 条覆盖 6 个技术维的 prompt，留 1 条域内 sunset prompt 作留出检验，复用每格约 200 步的既有产物，不新渲染也不新训练。

第三，复合奖励建议按四层组织：组内相对优势、CLIPScore 下限约束、6 维标准化求和、运动目标区间。动态程度维不能一味求大，必须按 prompt 的运动预期设区间，否则静态画面会在这一维上拿到不合理的高分。

第四，奖励攻击有公开一手证据。CoRe 报告固定潜在奖励在几百次更新内出现分布逃逸，分数上升而画面与运动质量下降；DDRL 用正向 KL 散度把策略锚定到离线数据分布，并同时保留扩散损失，以此缓解画质退化、过度风格化和多样性下降。这两篇都应当作为后续上线训练前必读的风险依据。

## 2 检索方法

本轮按原子词组分别检索英文词：GRPO video diffusion、DPO video generation preference、ReFL reward feedback video generation、flow matching GRPO、VBench video benchmark、CLIPScore evaluation metric、optical flow reward video generation、reward hacking video diffusion。检索只返回候选页面，随后用 crawl4ai 打开候选中的论文页、会议论文页、官方仓库与项目页读正文。下表只列本轮实际打开并读到正文的一手来源。

### 2.1 已查实的一手来源

| # | 来源 | URL | 本轮读到的要点 |
|---|---|---|---|
| 1 | DanceGRPO 论文（arXiv:2505.07818）与官方项目页 | https://arxiv.org/abs/2505.07818 ； https://dancegrpo.github.io/ | GRPO 用于扩散模型与整流流，覆盖三项任务与四个基础模型；奖励覆盖图像与视频美学、图文对齐、视频运动质量、二值反馈；项目页给出 HunyuanVideo 与 SkyReel-I2V 的视频奖励曲线，并写到使用 CLIP score 后 HPS 分数下降但画面更自然。 |
| 2 | Flow-GRPO 论文（arXiv:2505.05470） | https://arxiv.org/abs/2505.05470 | 用 ODE 到 SDE 的等价转换提供采样探索，并用去噪步数削减降低训练开销；GenEval 从 63% 提升到 95%；论文明确写到奖励攻击很少发生，奖励上升没有带来画质或多样性明显下降。 |
| 3 | Flow-GRPO 官方代码仓库 | https://github.com/yifan123/flow_grpo | 论文指定的官方实现入口，本轮确认仓库存在并有 2.6k 星；本轮未展开文件树。 |
| 4 | VideoDPO（CVPR 2025 开放获取页与项目页） | https://openaccess.thecvf.com/content/CVPR2025/html/Liu_VideoDPO_Omni-Preference_Alignment_for_Video_Diffusion_Generation_CVPR_2025_paper.html ； https://videodpo.github.io/ | 提出 OmniScore，同时考虑视觉质量与文本视频语义对齐；按 OmniScore 自动构造偏好对并按分数重新加权；在 VBench、HPS(V)、PickScore 上报告提升。 |
| 5 | OnlineVPO（arXiv:2412.15159） | https://arxiv.org/abs/2412.15159 | 指出图像级奖励模型因模态差距无法给出与人类对齐的视频偏好信号，视频质量评估模型更合适；采用在线 DPO 加课程式偏好更新，缓解离线偏好造成的优化不足。 |
| 6 | ImageReward / ReFL（NeurIPS 2023 会议页与 arXiv HTML 全文） | https://proceedings.neurips.cc/paper_files/paper/2023/hash/33646ef0ed554145eab65f6250fab0c9-Abstract-Conference.html ； https://arxiv.org/html/2304.05977v4 | ReFL 是面向评分器的直接调优算法；论文原文写到 ReFL 在一个随机选取的后段去噪步上直接优化扩散模型，前提是 ImageReward 在后段去噪步具备质量可辨识性。 |
| 7 | VELR（ICML 2026，PMLR 第 306 卷） | https://proceedings.mlr.press/v306/zhang26dc.html | 用集成式潜在奖励模型直接在潜空间预测奖励，绕开 VAE 解码器与视频奖励模型的反传；最多节省 150GB 显存，最低只需标准 ReFL 的 12.4% 显存；集成同时量化不确定性并缓解奖励攻击。 |
| 8 | PRFL（arXiv:2511.21541） | https://arxiv.org/abs/2511.21541 | 像素空间视频奖励模型只能在接近完成去噪且经过 VAE 解码之后工作，缺早期监督；PRFL 在潜空间完成偏好优化，可沿整条去噪链反传而不做 VAE 解码。 |
| 9 | Control-A-Video / ST-ReFL（arXiv:2305.13840） | https://arxiv.org/abs/2305.13840 | 用光流驱动的噪声初始化注入运动先验以减少闪烁；ST-ReFL 用多个奖励模型同时优化视频质量与运动一致性。 |
| 10 | NewtonRewards（arXiv:2512.00425） | https://arxiv.org/abs/2512.00425 | 用冻结工具模型从生成视频抽取可测代理量，光流作为速度代理，外观特征作为质量代理；用牛顿运动学约束与质量守恒奖励代替人类或视觉语言模型反馈。 |
| 11 | Diffusion-DRF（arXiv:2601.04153） | https://arxiv.org/abs/2601.04153 | 用冻结的视觉语言模型当评审，把 prompt 拆成多维问题并用密集 VQA 解释作为奖励，做可微优化而不需要偏好数据集；在未见过的 VBench-2.0 上总体比 Flow-GRPO 高 4.74%。 |
| 12 | CoRe（arXiv:2609.36245） | https://arxiv.org/abs/2609.36245 | 固定潜在奖励会快速发生潜在奖励攻击，分数保持高位而感知与运动质量下降；原因是几百次更新内生成器逃出奖励模型训练分布；办法是随生成器当前样本持续重训奖励模型，同时锚定真实视频偏好。 |
| 13 | DDRL（arXiv:2512.04332） | https://arxiv.org/abs/2512.04332 | 用正向 KL 散度把策略锚定到离线数据分布，把奖励最大化与扩散损失最小化结合；在高清视频生成任务上缓解画质退化、过度风格化与多样性下降。 |
| 14 | VBench 论文（arXiv:2311.17982）与官方仓库 | https://arxiv.org/abs/2311.17982 ； https://github.com/Vchitect/VBench | 论文定义 16 个评测维；官方 README 明确只有 subject_consistency、background_consistency、motion_smoothness、dynamic_degree、aesthetic_quality、imaging_quality 这六维支持自定义视频与 prompt，命令参数是 --mode=custom_input。 |
| 15 | CLIPScore（EMNLP 2021 论文页与官方仓库） | https://aclanthology.org/2021.emnlp-main.595/ ； https://github.com/jmhessel/clipscore | 无参考的图像描述评测指标，与人类判断相关性高；仓库代码计算图像与文本的 CLIP 余弦相似度，官方材料只针对图像描述任务，没有给出视频或时间维的定义。 |

### 2.2 未查实的事项

以下条目本轮没有找到可复核的一手页面，或者只看到链接没有展开正文。文中遇到这些点时只作推断，不作为结论。

- 没有找到把 GRPO、DPO、ReFL 直接用于 MiniMax H3 的公开论文或官方仓库。本轮所有视频侧证据都来自其他基础模型。
- 没有找到任何公开资料说明 Fizgig CLI 是否允许插入外部奖励回调。这需要后续在本地读 CLI 源码确认，属于内部实现问题，不能靠网络检索下结论。
- 没有打开 VideoDPO 的代码仓库 https://github.com/CIntellifusion/VideoDPO 与 PRFL 项目页 https://hy-video-prfl.github.io/HY-VIDEO-PRFL/ ，只在项目页或检索摘要里看到链接。
- VBench 6 维是否提供对生成过程可导的接口，官方没有正面说明。本轮根据输入是 mp4、由 decord 解码、由冻结模型计算这三点，把它归为黑盒采样反馈；这一归类属于工程推断。
- 把 VBench 6 维、CLIPScore 与光流项组合成一个标量奖励的具体权重，没有找到公开的一手配方。第 4 节给出的权重是工程初值，没有论文出处。
- 在 H3 上加奖励计算后的额外显存与单步耗时，没有公开数字，也没有本轮实测。
- 曾经检索到 Alibaba ROLL 的 Reward_FL 文档链接，但打开后页面显示该路径不在主分支中，本轮不把它列为依据。

## 3 可微奖励与采样反馈的分界

### 3.1 两条路线对照

| 路线 | 代表方法 | 奖励形态 | 是否要求可微 | 对 SuperTuner 的适配性 |
|---|---|---|---|---|
| 后段直接回传 | ReFL、ST-ReFL | 单个标量分数，来自可导评分器 | 要求，梯度要穿过随机选取的后段去噪步 | 视频版需要时序奖励模型；图像版只能证明机制，不能当视频证据 |
| 潜空间直接回传 | PRFL、VELR | 潜在奖励模型输出 | 要求，但不需要 VAE 解码 | 显存开销比像素空间低，适合消费卡，但要先有潜在奖励模型 |
| 密集可微评审 | Diffusion-DRF | 冻结视觉语言模型的多维问答与解释 | 要求，评审器本身要能反传 | 不需要偏好数据，但引入了视觉语言模型的前向与反向开销 |
| 组内策略梯度 | DanceGRPO、Flow-GRPO | 任意黑盒标量，包含视频运动质量与二值反馈 | 不要求 | 每条 prompt 要采样一组视频；流模型需要 ODE 到 SDE 的转换 |
| 偏好对优化 | VideoDPO、OnlineVPO | 成对胜负标签，由 OmniScore 或视频质量评估模型构造 | 不要求 | 要用已有视频构造偏好对；在线版需要边训边生成 |
| 可验证奖励 | NewtonRewards | 光流与外观特征算出的物理量约束 | 不要求 | 物理任务专用，思路可借，不能整体搬到通用视频生成 |
| 过滤式选择 | Best-of-N、阈值二值奖励 | 黑盒标量或二值标签 | 不要求 | 最适合离线阶段先验证奖励定义 |

### 3.2 直接回答哪些需要可微奖励

需要可微奖励的情况只有一类：把奖励当损失函数，让梯度从评分器回到扩散模型或流模型的参数。ReFL 在一个随机的后段去噪步上做这件事；PRFL 与 VELR 把评分器搬进潜空间，从而沿整条去噪链反传且不做 VAE 解码；Diffusion-DRF 让冻结视觉语言模型的密集问答输出参与反传。这类方法都要求评分器对生成内容可导，且都要承担反传开销。

可以用采样反馈的情况包括 GRPO 系、DPO 系、Best-of-N 和可验证奖励。这些方法只对生成视频打一个标量或者构造一个偏好对，打分器可以是冻结模型、无法回传的模型，也可以是人工。VBench 6 维和 CLIPScore 在 SuperTuner 里都属于这一类。

### 3.3 VBench 6 维与 CLIPScore 的归类理由

VBench 官方仓库写明六个技术维支持自定义视频，评测命令读取视频文件。项目此前恢复环境时已经核实六维分别依赖 DINOv2、CLIP、AMT、RAFT、美学预测器与 MUSIQ，本轮没有找到这些维度对生成过程可导的官方接口，因此按黑盒采样反馈处理。

CLIPScore 的官方仓库计算图像与文本的余弦相似度，图像编码器本身对像素可导，所以理论上能接进 ReFL。但是这条路径必须经过 VAE 解码，而且本地脚本 docs/development/eval/clip_prompt_adherence.py 的注释已经写明 CLIP 对时序不敏感，只能量画面内容匹配。因此本项目把 CLIPScore 当作提示词遵循度的打分器，不当作时间质量的证明。

光流相关奖励同样按采样反馈处理。VBench 的 motion_smoothness 依赖 AMT 模型读取视频，NewtonRewards 用冻结光流模型抽取速度代理量，两者都不需要把梯度传回生成器。

## 4 把 VBench 6 维与 CLIPScore 组成可优化奖励

### 4.1 打分与标准化

对第 p 条 prompt 生成 G 条样本，每条记为 v(p,g)。先算两个分数：s_clip 按现有 CLIP 脚本的评分方式计算，均匀采 4 帧取图像向量均值后与 prompt 文本向量算余弦；s_k 是第 k 个 VBench 技术维的分数，k 取 subject_consistency、background_consistency、motion_smoothness、dynamic_degree、aesthetic_quality、imaging_quality 六项。

标准化要用一份冻结的对照分布。建议用基础模型在同样 12 条 prompt 上生成的 mp4 算每一维的均值 μ_k 与标准差 σ_k，再算 z_k = (s_k - μ_k) / σ_k，并截断到 [-3, 3]。这样六维的量纲不同也不会让某一维独占总分。CLIPScore 同样做一次标准化，记为 z_clip。

dynamic_degree 需要单独处理。VBench 把它设计成评测维，分数高表示运动多，但奖励不能直接奖励运动多。本方案把它改成区间约束：先看 prompt 的 expected_attributes 与运动描述，例如 slow pan、gentle camera drift 归到低运动组，runs across、explode 归到高运动组，再算 d = -max(0, |s_dd - target_dd| - band)。如果本轮无法给出可靠的目标值，就把 dynamic_degree 暂不列入加分项，只列惩罚项，避免静态视频拿高分。这里的分组只是描述 prompt 的运动预期，不引入新的评测维度。

### 4.2 标量奖励与组内优势

总分按下面的式子构造：

```text
R(p,g) = z_clip + α · mean(z_subject, z_background, z_smooth, z_aesthetic, z_imaging)
         + β · d - γ · penalty

penalty = 1[ z_clip < -δ ] · (-z_clip - δ)
        + Σ_k 1[ z_k < -η ] · (-z_k - η)
```

这里 z_clip 是提示词遵循度的主项，mean 是五个质量维的平均，d 是运动区间约束，penalty 对遵循度和质量维的倒退额外扣分。组内相对优势按 GRPO 的写法计算：A(p,g) = (R(p,g) - mean_g R(p,g)) / (std_g R(p,g) + ε)。归一化让各维的绝对量纲进一步变次要，只保留同一条 prompt 内部的相对好坏。

权重初值定为 α=1.0、β=0.5、γ=1.0、δ=0.02、η=1.0。δ 取 0.02 的依据是现有 CLIP 分数的格间差只有 0.001 到 0.003 的量级，阈值留了约十倍余量。这些数值是工程初值，必须用第 5 节的离线验证调整，不能直接当训练配置。

### 4.3 使用边界

离线阶段只计算 R 与 A，不更新任何参数。训练阶段如果把 A 当 GRPO 优势，就属于采样反馈，仍然不需要可微奖励。只有当项目决定走 ReFL、PRFL 或 Diffusion-DRF 这条线时，才需要把奖励换成可导形式，那时才需要新的 GPU 训练与额外的奖励模型。

## 5 不需要新 GPU 训练的离线验证方案

本方案复用每格约 200 步的既有训练产物，不新增训练步数，不新渲染视频，也不启动新的 GPU 任务。目标是先证明奖励定义可用，再决定是否接入训练。

### 5.1 取 12 条冻结 prompt

从 docs/development/eval/prompts/video_eval_h3_v1.json 的 13 条里取 12 条，按六个技术维各取两条，留出 in_domain_sunset_01 不参与奖励，只作留出检验。对应关系如下。

| 技术维 | prompt id |
|---|---|
| subject_consistency | subject_identity_01、subject_identity_02 |
| background_consistency | background_scene_01、background_scene_02 |
| motion_smoothness | motion_camera_01、motion_camera_02 |
| dynamic_degree | action_dynamic_01、action_dynamic_02 |
| aesthetic_quality | style_aesthetic_01、in_domain_sunset_02 |
| imaging_quality | style_aesthetic_02、product_static_04 |
| 留出，不进奖励 | in_domain_sunset_01 |

### 5.2 数据与打分步骤

第一步，读取 docs/experiments/stage2-matrix-results.md 记录的 M1 到 M6 以及定稿轮 F1 到 F3 的渲染 mp4。这些视频都是 24fps、24 帧，来自同种子同采样配置，符合 VBench 自定义输入的格式要求。

第二步，在 product 的 vbench_env 里按六维逐维跑 --mode=custom_input，把每条视频的六个分数落盘。

第三步，用 docs/development/eval/clip_prompt_adherence.py 算同一批视频的 CLIPScore，沿用 4 帧取样方式。

第四步，按第 4 节算 μ、σ、z、d、penalty、R 与 A，输出一张按 prompt 与格对齐的表。全程只读已有 mp4 与已有评分脚本，不调用模型训练入口。

### 5.3 四项校验与通过标准

第一项，看复合 R 与已有人工盲评名次是否一致。若 R 把盲评靠后的格排在前面，说明权重需要改。

第二项，看 R 能否分开已知有差异的格。stage2 记录里 M1 与 M6 的 CLIP 均值有差别，虽然差别只有千分之几，但方向已知。若 R 对这对格完全无区分，说明奖励分辨率不够。

第三项，看奖励攻击迹象。重点看某一维上升同时其他维下降，尤其是 dynamic_degree 上升而 motion_smoothness 下降，或者 CLIPScore 上升而 subject_consistency、background_consistency 下降。出现这种组合就先不要上线训练。

第四项，看留出的 in_domain_sunset_01。若只有参与奖励的 12 条 prompt 分数上升而留出条目不升反降，说明奖励在背打分集，不能认定有效。

四项都通过，才把这组权重与奖励定义交给后续训练接入。任何一项不通过，都先调权重或更换维度组合，仍然不需要新 GPU 训练。

## 6 禁止项

第一，不把图像 RL 当视频 RL。SD3.5 与 FLUX 上的 Flow-GRPO 结果、ImageReward 与 ReFL 的图像实验只能证明机制可行，不能作为视频效果的依据。视频侧依据只能是 VideoDPO、OnlineVPO、DanceGRPO 的 HunyuanVideo 与 SkyReel-I2V 结果、VELR、PRFL、Control-A-Video 与 NewtonRewards。CLIPScore 必须按 4 帧采样的视频口径使用，并且必须和时间维一起看。

第二，不在 H3 上做蒸馏类实验。AGENTS.md 已写明 H3 社区许可禁止用 H3 的产出或权重训练非 H3 系模型，DMD 与 DMAD 这类蒸馏不能做。奖励反馈若上线，只能在 H3 系模型上进行，产物继续受 H3 许可约束。

第三，不绕过 CLI。训练走 Fizgig CLI，评测走仓库里已留档的脚本。离线验证只读现有 mp4 与评分脚本，不写新的训练入口，不直接调用模型 forward 去改权重，不用临时脚本代替正式流程。

第四，不把 VBench 分数当提示词遵循度。VBench 6 维全是质量维，没有一维直接测文本与视频的对应。遵循度必须由 CLIPScore 与人工盲评提供。

第五，不在没有留出 prompt 的情况下宣称奖励有效。留出条目是判断奖励是否背打分集的唯一低成本手段，离线验证报告里必须写出留出条目的分数。

## 7 后续要补查的事项

第一，在本地读 Fizgig CLI 源码，确认是否支持插入外部奖励回调，以及评测脚本能否在训练循环里按步调用。

第二，查清 H3 推理与训练时 VAE 解码的可访问性。这决定 CLIPScore 能否走可微路线，也决定离线打分是否需要额外解码开销。

第三，为 dynamic_degree 建立 prompt 到目标运动区间的映射。可以借 expected_attributes 与人工标注，但必须先确认 12 条 prompt 每条的目标值，再谈 β 的取值。

第四，若第 5 节的验证通过，再设计组内采样规模与步数。本文不写训练循环的实现，因为那会超出本轮只读调研的范围。

## 8 来源清单

1. DanceGRPO 论文：https://arxiv.org/abs/2505.07818
2. DanceGRPO 项目页：https://dancegrpo.github.io/
3. Flow-GRPO 论文：https://arxiv.org/abs/2505.05470
4. Flow-GRPO 官方仓库：https://github.com/yifan123/flow_grpo
5. VideoDPO，CVPR 2025 开放获取页：https://openaccess.thecvf.com/content/CVPR2025/html/Liu_VideoDPO_Omni-Preference_Alignment_for_Video_Diffusion_Generation_CVPR_2025_paper.html
6. VideoDPO 项目页：https://videodpo.github.io/
7. OnlineVPO 论文：https://arxiv.org/abs/2412.15159
8. ImageReward / ReFL，NeurIPS 2023 会议页：https://proceedings.neurips.cc/paper_files/paper/2023/hash/33646ef0ed554145eab65f6250fab0c9-Abstract-Conference.html
9. ImageReward / ReFL，arXiv 全文：https://arxiv.org/html/2304.05977v4
10. VELR，ICML 2026 / PMLR：https://proceedings.mlr.press/v306/zhang26dc.html
11. PRFL 论文：https://arxiv.org/abs/2511.21541
12. Control-A-Video / ST-ReFL 论文：https://arxiv.org/abs/2305.13840
13. NewtonRewards 论文：https://arxiv.org/abs/2512.00425
14. Diffusion-DRF 论文：https://arxiv.org/abs/2601.04153
15. CoRe 论文：https://arxiv.org/abs/2609.36245
16. DDRL 论文：https://arxiv.org/abs/2512.04332
17. VBench 论文：https://arxiv.org/abs/2311.17982
18. VBench 官方仓库：https://github.com/Vchitect/VBench
19. CLIPScore，EMNLP 2021 论文页：https://aclanthology.org/2021.emnlp-main.595/
20. CLIPScore 官方仓库：https://github.com/jmhessel/clipscore