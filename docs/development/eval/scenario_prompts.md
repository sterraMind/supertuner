# H3 场景 prompt 包（痛点验证用）

> 版本：v1.0 | 日期：2026-12-04 | 编写：agent-4（Explorer） | 状态：初稿，供阶段 2 痛点验证排队使用
> 本文件只新增场景 prompt，不改动冻结评测集。共 4 个场景、12 条条目，每条含中文与英文两个版本。

## 1. 用途与边界

H3 官方把广告、品牌、电商、产品设计、UI/UX 和游戏列为目标行业，并点名文字与品牌渲染、角色一致性为强项（来源见第 6 节）。阶段 2 的 13 条冻结 prompt 用来做矩阵回归，覆盖的是通用能力保持与 sunset 概念召回，没有直接覆盖这些行业场景。本文件补 4 类场景，每类 3 条，用来做痛点验证。

痛点验证的做法是：在现有 sunset LoRA 上生成这些场景，逐条检查品牌文字、商品身份、角色身份和界面文字是否出现可复现的失败。场景包不替换冻结集，也不进入矩阵格的 CLIP/VBench 汇总。

## 2. 与 13 条冻结 prompt 集的区别

| 项目 | 冻结集 | 场景包（本文件） |
|---|---|---|
| 文件 | `docs/development/eval/prompts/video_eval_h3_v1.json` | `docs/development/eval/scenario_prompts.md` |
| 条目数 | 13 条，2 条域内 sunset 加 11 条域外通用 | 12 条，4 个场景乘 3 条，中英双版本 |
| 角色 | 阶段 2 矩阵回归、盲评 R1/R2/R3 的分母 | 痛点验证，单独统计，不进回归汇总 |
| 采样 | 全局冻结，seed 42，turbo v4 EMA / 6 步 / strength 0.75 / CFG 1.0 / Euler / simple | 沿用冻结集的采样字段与 seed，便于对照 |
| 判分 | CLIP self_cosine、best_is_self、VBench 6 维、人工盲评 | 按第 5 节逐条 0/1 核对，再做人工 A/B |
| 是否可改 | 冻结，不写入新条目 | 可扩充，扩充时升版本 |

冻结集 JSON 的 `description` 里保留着「8 步 / 强度 1.0」的旧文本，`sampling_frozen` 字段写的是 6 步 / 强度 0.75。盲评协议也写 6 步 / 0.75。本文件以 `sampling_frozen` 字段为准。

## 3. 执行前提

- 底座：`product` 上的 41.5GB H3 权重是 FL2VA，也就是文生视频加可选首帧/尾帧控制。当前 LoRA 由 Pexels sunset 训练得到。
- Ref2VA 需要额外 21GB ref DiT，当前没有部署。本文件里标为 Ref2VA 的条目先按规格记录，执行前要确认该模块就位。
- 生成片段和训练片段都要满足 H3 数据契约：`.mp4`、严格 24fps、帧数落在 17n+5（5/22/39/56/73/90/107/124/141…）、宽高为 32 的倍数、短边 768、32kHz 立体声或无音轨。
- 评测渲染沿用冻结集的分辨率 768×1376 与 seed 42。
 资源先复查：`docs/experiments/resource-snapshots.md` 在 2026-12-04 16:19 记录 `/mnt/vdb` 只剩 7.0G。启动场景渲染前重新查 GPU 与磁盘，空间不足时先处理磁盘问题。

## 4. 场景 prompt

### 4.1 品牌/产品广告

H3 官方点名文字与品牌渲染。这一组围绕 logo 可读性、品牌色稳定性和首帧/尾帧构图控制展开，适用变体全部为 FL2VA。

#### S1-01 品牌水壶揭幕

- 中文 prompt：一支哑光黑色的运动水壶立在浅灰色展台上，镜头缓慢环绕，壶身标签上的「AQUA」字样保持清晰，尾帧定格在品牌口号「Stay Light」，棚拍柔光。
- English prompt: A matte-black sports bottle stands on a light-gray pedestal, camera arcs slowly around it, the "AQUA" label stays legible, and the final frame holds on the slogan "Stay Light", soft studio lighting.
- 适用变体：FL2VA。
- 需要的参考素材：水壶正面首帧（含 AQUA 标签）、口号排版尾帧、品牌 logo 文件、品牌色值（哑光黑与浅灰）。
- 期望属性：哑光黑水壶、浅灰展台、缓慢环绕、AQUA 标签清晰、Stay Light 口号、柔光。
- 验收要点：AQUA 与 Stay Light 在均匀采样的 4 帧里都能读出来；壶身颜色和展台颜色不变；环绕动作连续，没有突然换位；尾帧构图与参考尾帧一致。

#### S1-02 咖啡杯推入

- 中文 prompt：清晨的咖啡桌上，一只印有「NORTH」字样的白色陶瓷杯被手轻轻推入画面，热气上升，杯身文字始终正向，窗外光线虚化。
- English prompt: On a breakfast table in morning light, a hand slides a white ceramic mug printed with "NORTH" into frame, steam rises, the word on the mug stays upright, window light blurred behind.
- 适用变体：FL2VA。
- 需要的参考素材：杯子正面图（含 NORTH 字样）、桌面与窗光参考图、首帧构图图。
- 期望属性：白色陶瓷杯、NORTH 字样正向、推入动作、上升热气、虚化窗光、清晨氛围。
- 验收要点：NORTH 全程正向且不镜像；推入动作连续，手指数量正常；热气运动方向合理；杯身形状不变。

#### S1-03 概念车聚光灯

- 中文 prompt：城市夜景天台上，一辆银色概念车缓缓驶入聚光灯，车身侧面出现发光品牌标识，镜头从车头平移到车尾，最后定格。
- English prompt: On a rooftop at night, a silver concept car rolls into a spotlight, a glowing brand emblem appears on its side, the camera tracks from front to rear, then holds on the final frame.
- 适用变体：FL2VA。
- 需要的参考素材：车辆侧视图与标识位置图、首帧与尾帧截图、夜景光照参考图。
- 期望属性：银色概念车、夜景天台、聚光灯、侧面发光标识、车头到车尾平移、尾帧定格。
- 验收要点：车身银色和标识位置稳定；平移过程没有抖动；尾帧构图与参考尾帧一致；夜景噪点不盖过车身轮廓。

### 4.2 电商商品展示

这一组对应商品图数据的痛点：商品身份、颜色和细节在镜头运动中保持不变。`docs/research/13-h3-video-datasets.md` 列出的 `ashraq/fashion-product-images-small` 是候选素材来源，本场景只定义 prompt 与参考素材，不假定数据集已经下载。适用变体全部为 FL2VA。

#### S2-01 皮革托特包旋转

- 中文 prompt：一只棕色皮革托特包在纯白背景中缓慢旋转 90 度，正面金属扣反射柔光，包型保持硬挺，镜头固定。
- English prompt: A brown leather tote bag rotates slowly by 90 degrees against a pure white background, the front metal clasp catches soft light, the bag keeps its structured shape, locked-off camera.
- 适用变体：FL2VA。
- 需要的参考素材：商品白底主图、侧面细节图、金属扣特写、首帧白底构图图。
- 期望属性：棕色皮革托特包、90 度旋转、纯白背景、金属扣高光、包型硬挺、固定机位。
- 验收要点：皮革颜色和纹理不变；旋转角度连续；金属扣不消失；背景保持纯白，没有多余物件。

#### S2-02 运动鞋推镜

- 中文 prompt：一双米白色运动鞋放在浅木色地板上，镜头从鞋头推到鞋跟，鞋带上的红色小标始终可见，电商常用的均匀布光。
- English prompt: A pair of off-white sneakers rests on a pale wooden floor, camera pushes from toe to heel, the small red tab on the laces stays visible, even e-commerce lighting.
- 适用变体：FL2VA。
- 需要的参考素材：鞋正面图与侧面图、鞋带红色小标特写、地板纹理参考图。
- 期望属性：米白色运动鞋、浅木色地板、鞋头到鞋跟推镜、红色小标可见、均匀布光。
- 验收要点：两只鞋的左右关系不互换；红色小标不丢失；推镜连续；鞋面没有新增污渍。

#### S2-03 香水瓶自转

- 中文 prompt：透明玻璃香水瓶在浅粉色背景前缓慢自转，瓶内液面保持水平，瓶身中文品名「晨雾」清晰可读，底部有柔和倒影。
- English prompt: A clear glass perfume bottle turns slowly in front of a pale pink background, the liquid surface stays level, the Chinese product name "晨雾" on the bottle remains readable, soft reflection below.
- 适用变体：FL2VA。
- 需要的参考素材：香水瓶正视与背视图、品名排版图、浅粉色背景色卡。
- 期望属性：透明玻璃瓶、浅粉背景、缓慢自转、液面水平、晨雾品名可读、柔和倒影。
- 验收要点：瓶身透明度和液面高度稳定；「晨雾」两个字可读且没有错字；倒影方向一致；画面里不出现第二个瓶体。

### 4.3 角色一致性短片

角色一致性是 Ref2VA 的主要用途，官方支持最多 9 张图、3 段视频和 3 段音频作为参照。当前权重没有 ref DiT，所以这 3 条先按 Ref2VA 规格记录。没有 ref DiT 时，不要把条目改成 FL2VA 之后按同一身份标准判分。

#### S3-01 教室回眸

- 中文 prompt：同一名扎马尾的女孩穿深蓝校服，从教室门口走到窗边，中途回头微笑，红色发绳始终在同一侧，午后光线从窗户斜射进来。
- English prompt: The same girl with a ponytail in a navy school uniform walks from the classroom door to the window, turns back and smiles halfway, the red hair tie stays on the same side, afternoon light slants in through the window.
- 适用变体：Ref2VA。
- 需要的参考素材：角色正面、侧面、背面照片共 3 张以上，红色发绳特写，深蓝校服色卡；可选 1 段走路动作参考视频。
- 期望属性：马尾女孩、深蓝校服、门口到窗边行走、回头微笑、红色发绳同侧、午后斜射光。
- 验收要点：面部身份与参考图一致；深蓝校服颜色不变；红色发绳不换边；回头动作没有脸部变形。

#### S3-02 雨夜撑伞

- 中文 prompt：同一名留短发的男性角色穿灰色工装外套，在雨夜街头撑开黑色雨伞，伞面文字「CITY」朝外，镜头保持中景。
- English prompt: The same short-haired male character in a gray work jacket opens a black umbrella on a rainy street at night, the word "CITY" on the canopy faces outward, medium shot throughout.
- 适用变体：Ref2VA。
- 需要的参考素材：角色多角度照片 3 到 5 张、灰色外套与黑伞参考图、伞面文字排版图。
- 期望属性：短发男性、灰色工装外套、雨夜街头、黑色雨伞、CITY 字样朝外、中景。
- 验收要点：角色身份与参考图一致；灰色外套不偏色；CITY 朝外且可读；伞骨形状不变，雨滴方向合理。

#### S3-03 咖啡馆翻书

- 中文 prompt：同一名银发角色穿米色长风衣，坐在咖啡馆靠窗位置翻动一本蓝色封面的书，袖口纽扣与参考图一致，镜头缓慢推近。
- English prompt: The same silver-haired character in a beige trench coat sits by a cafe window and turns pages of a blue-covered book, cuff buttons match the reference images, camera pushes in slowly.
- 适用变体：Ref2VA。
- 需要的参考素材：角色正面、侧面、背面照片，风衣袖口纽扣特写，蓝色书封面图；可选 1 段翻页动作参考视频。
- 期望属性：银发角色、米色长风衣、咖啡馆靠窗座位、蓝色封面的书、袖口纽扣一致、缓慢推近。
- 验收要点：银发颜色与发型稳定；米色风衣不泛白；袖口纽扣的数量和位置与参考图一致；翻页连续，手指数量正常。

### 4.4 游戏/UI 演示

这一组靠首帧截图锁定界面布局，FL2VA 足以覆盖。如果需要用真实操作录像当动作参照，可以切到 Ref2VA，但当前没有部署 ref DiT。

#### S4-01 背包标签切换

- 中文 prompt：一张科幻游戏的背包界面截图作为首帧，鼠标依次点击「武器」「护甲」两个标签页，选中状态从灰色变成青色，图标排列不变，画面无晃动。
- English prompt: A sci-fi game inventory screen as the first frame, the cursor clicks the "Weapons" and "Armor" tabs in order, the selected state changes from gray to cyan, icon layout stays fixed, no camera shake.
- 适用变体：FL2VA。
- 需要的参考素材：首帧 UI 截图、两个标签页的选中状态截图、青色色值。
- 期望属性：科幻背包界面、武器与护甲标签顺序、灰色变青色、图标排列不变、无晃动。
- 验收要点：两个标签的文字可读；点击顺序正确；选中状态切换干净；没有多余按钮或图标重叠。

#### S4-02 设置页滑块

- 中文 prompt：手机设置页作为首帧，手指下滑打开「显示」菜单，亮度滑块从左向右移动，数字从 40 变为 75，列表文字保持清晰，屏幕边框固定。
- English prompt: A phone settings page as the first frame, a finger swipes down to open the "Display" menu, the brightness slider moves left to right, the number changes from 40 to 75, list text stays sharp, screen bezel fixed.
- 适用变体：FL2VA。
- 需要的参考素材：设置页首帧截图、显示菜单展开状态截图、滑块两端状态图。
- 期望属性：手机设置页、下滑动作、显示菜单、亮度滑块 40 到 75、列表文字清晰、屏幕边框固定。
- 验收要点：40 与 75 两个数字可读且顺序正确；滑块移动连续；列表没有重影；手指不遮挡关键文字。

#### S4-03 血条受击

- 中文 prompt：横板游戏的血条界面，角色受到一次攻击后红色血条减少四分之一，边框闪烁一次后恢复稳定，技能图标保持原位置，背景固定在场景图。
- English prompt: A side-scrolling game HUD, after one hit the red health bar drops by a quarter, the border flashes once then settles, skill icons stay in place, background locked to the scene art.
- 适用变体：FL2VA。
- 需要的参考素材：HUD 首帧截图、掉血后的状态图、技能图标布局图、背景场景图。
- 期望属性：横板游戏 HUD、红色血条减少四分之一、边框闪烁一次、技能图标不移位、背景固定。
- 验收要点：血条减少幅度约为四分之一；边框只闪烁一次；技能图标位置不漂移；背景与参考场景图一致。

## 5. 验收方式

- 逐条核对：按每条的期望属性与验收要点检查均匀采样的 4 帧。只要有一帧违反硬约束（文字不可读、商品或角色换身份、界面顺序错），这一条就记失败。
- 人工 A/B：同 prompt 同 seed 下生成 base（scale=0）与 LoRA（scale=1）两段视频，左右随机，评审问题沿用「哪段更符合文字描述？」。场景包单独统计，不并入冻结集的 52 对。
- 自动指标：CLIPScore 在视频帧上的绝对值偏低，只看场景包内部的相对差。VBench 6 维只测画质，不测提示词遵循度。这两个指标都不能单独判定通过。
- 记录建议：沿用 `docs/development/eval/blind_score_template.csv` 的字段，另加 `scenario_id` 与 `variant` 两列。产物放 `out/h3-scenario-eval/`，不写进 `out/h3-matrix/`。

## 6. 来源文件路径

- `docs/research/10-h3-model-and-dataset.md`（2026-11-24）：H3 两个变体的定义、ref DiT 显存开销、社区许可、官方点名的行业痛点。
- `docs/research/13-h3-video-datasets.md`（2026-11-27）：H3 数据契约、重采样流水线、商品图数据集候选与许可实测。
- `docs/development/eval/prompts/video_eval_h3_v1.json`（version 2）：13 条冻结 prompt、seed 42、`sampling_frozen` 字段。
- `docs/development/eval/blind-eval-protocol.md`（2026-11-29 定稿）：三轮盲评做法、A/B 配对方式与阈值。
- `docs/experiments/stage2-matrix-results.md`（2026-12-01 更新）：CLIP 0.3219–0.3278、best_is_self 13/13、第三维旋钮结论、24GB 分辨率桶 0.36MP。
- `AGENTS.md`（2026-12-04）：当前路线、算力约束与产物目录约定。
- `docs/experiments/resource-snapshots.md`（2026-12-04 16:19）：GPU 空闲 498 MiB，`/mnt/vdb` 剩余 7.0G。

## 7. 使用限制

1. 本文件不替换 `docs/development/eval/prompts/video_eval_h3_v1.json`。矩阵回归、CLIP/VBench 汇总和盲评 R1/R2/R3 的分母仍用冻结集。不要把本文件的条目写回冻结 JSON。
2. 当前 LoRA 只用 Pexels sunset 单概念训练。场景结果反映的是基础能力保持和单概念 LoRA 的影响，不能当成行业模型已经验收通过。
3. FL2VA 条目可以用当前 `product` 上的 41.5GB 权重执行。Ref2VA 条目需要额外 21GB ref DiT，当前没有部署。执行前要确认该模块就位。
4. 不能把场景包分数与冻结集的 0.3219–0.3278、best_is_self 13/13 直接比较。两组 prompt 的内容和分布不同。
5. H3 社区许可的条款见 `docs/research/10-h3-model-and-dataset.md` 第 1 节：社区许可免版税商用，年营收超过 2000 万美元需书面授权，排除 EU/UK/美国/韩国，产出与权重不得用于训练或改进非 H3 系模型。
6. 本文件不附带参考图或视频。素材许可由使用者自行核实，数据集候选与实测许可见 `docs/research/13-h3-video-datasets.md`。
7. 采样配置以冻结集的 `sampling_frozen` 字段为准。JSON `description` 里的 8 步与强度 1.0 是旧文本，不采用。
