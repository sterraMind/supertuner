# 经验记录：踩过的问题、原因与避免办法

版本：1.0（2026-12-04）
适用范围：SuperTuner 全部会话。本文件记录真实发生过的问题，每条写清现象、原因、当时的做法、以后怎么避免。新增条目请追加到对应分类末尾，不要改写已解决条目的结论。

## 一、远端机器与环境

### 1.1 dev4090 的 WSL 发行版变成只读，47GB 权重全部丢失

- 现象：下载 H3 权重到最后一个小文件时报 `OSError: I/O error: IO Error: Read-only file system (os error 30)`，随后 `wsl -d Ubuntu-24.04 --exec` 报 `Wsl/Service/CreateInstance/E_FAIL`。
- 原因：默认发行版的 ext4.vhdx 放在 C 盘，47GB 权重把它写满（C 盘剩 0.1GB），Linux 内核把 ext4 切成只读。
- 当时的做法：先清缓存腾出 8.9GB，仍不足以启动；确认 D 盘被 podman 活动盘占用、R 盘是内存盘之后，经用户批准 `wsl.exe --unregister Ubuntu-24.04`，永久删除 62.46GB 的 vhdx。
- 避免办法：往远端写大文件之前先跑 `df -h /` 和 `df -h <目标目录>`，确认目标目录不在系统盘所在的虚拟磁盘上；权重一律放独立数据卷。训练机选原生 Linux（现用 product），不要用 WSL 默认发行版装权重。

### 1.2 uv 缓存写在系统盘，装依赖报 No space left on device

- 现象：`uv pip install -r requirements.txt` 报 `error: Failed to download nvidia-cublas==13.8.1.7 ... No space left on device (os error 28)`，此时根分区只剩 2.1GB。
- 原因：uv 默认缓存目录是 `/root/.cache/uv`，位于根分区。
- 当时的做法：`export UV_CACHE_DIR=/mnt/vdb/fizgig/uv-cache` 后重跑成功。
- 避免办法：在远端机器上装任何依赖之前先导出 `UV_CACHE_DIR` 到数据卷；本机跑 engine 测试时同理（用 `.tmp-run/uv-cache`）。

### 1.3 把 dev4090 的代理地址搬到独立 Linux 机器，克隆超时 131 秒

- 现象：在 kpai-cui-api-1 上 `git clone` 走 `172.28.0.1:7897` 代理，超时 131 秒。
- 原因：`172.28.0.1` 是 dev4090 那台 Windows 宿主上 WSL 的网关地址，对独立 Linux 机器不存在。
- 当时的做法：先探测直连（pypi.org、codeload.github.com、hf-mirror.com 都返回 200），确认该机器不需要代理，改直连。
- 避免办法：到新机器先做连通性探测，再决定是否配代理；不要照搬另一台机器的代理地址。

### 1.4 huggingface_hub 走 hf-mirror 报 FileMetadataError

- 现象：`python -m fizgig.scripts.fetch_models` 全部 `[fail] LocalEntryNotFoundError`，内层是 `FileMetadataError: Distant resource does not seem to be on huggingface.co`。
- 原因：hf-mirror 对文件地址返回 308 跳转，跳转后的 CDN 响应缺少 `X-Linked-*` 与 `ETag` 头，huggingface_hub 据此判定不是 huggingface 资源。同一个地址用 `curl -L` 直接下载正常（206，30MB 用时 2.4 秒）。
- 当时的做法：改 `curl -L --fail --retry 3 -C -` 逐文件下载，支持断点续传，55MB/s 下完 41.5GB。
- 避免办法：在镜像站下载大文件时优先用 curl 直接下载并支持续传，不要依赖 `hf_hub_download`；把文件大小当作校验依据。

### 1.5 product 上没有系统 ffmpeg 和 ffprobe

- 现象：重采样脚本报 `No such file or directory: 'ffprobe'`，11 段视频全部跳过。
- 原因：该机器没装 ffmpeg（`which` 全空，dpkg 里也没有）。
- 当时的做法：转码用 venv 里 `imageio_ffmpeg.get_ffmpeg_exe()` 提供的二进制，探测改用 venv 里已有的 OpenCV（`cv2.VideoCapture` 读宽高、帧率、帧数）。
- 避免办法：写脚本之前先 `which ffmpeg ffprobe` 确认；不要把 ffmpeg 二进制当 ffprobe 用（传 `-show_streams` 会退出码 8）。

### 1.6 Python 函数内给模块级变量赋值触发 UnboundLocalError

- 现象：`UnboundLocalError: cannot access local variable '_FFPROBE' where it is not associated with a value`。
- 原因：函数体内对 `_FFPROBE` 赋值，Python 把它当作局部变量，前面的读取就找不到绑定。
- 当时的做法：把探测逻辑拆到独立函数，用参数传值，不再依赖模块级变量赋值。
- 避免办法：函数内需要改模块级变量时显式写 `global`，或者干脆不用模块级可变状态。

### 1.7 VBench 硬编码调用 unzip，机器上没有 unzip

- 现象：`vbench/utils.py:286` 拼出 `['unzip','-d',...]`，`:290` `subprocess.run(..., check=True)` 直接失败。
- 原因：上游写死命令名，`sudo -n` 需要密码装不了 apt 包。
- 当时的做法：先在 `~/.local/bin/unzip` 放一个包装器（优先调用 Windows 侧的 7z，没有就退回 Python zipfile），验证解压 raft 权重成功。事后自查：更现成的做法是 `python -m zipfile -e` 或 conda-forge 的 unzip，写包装器属于多余动作。
- 避免办法：遇到缺命令先查有没有现成的替代（标准库、conda-forge、镜像），确认没有再自己补；补的时候也优先用标准库而不是另写一个包装器。

### 1.8 VBench 权重下载被截断，torch.load 报中央目录缺失

- 现象：`PytorchStreamReader failed reading zip archive: failed finding central directory`。
- 原因：首次下载中断，留下 103,772,258 字节的不完整文件。
- 当时的做法：从 IQA-PyTorch 的 release 地址重下，得到完整 108,610,983 字节，`torch.load` 通过。
- 避免办法：下载后比对预期字节数再加载；加载失败先看文件大小，不要先怀疑代码。

### 1.9 VBench 依赖 pkg_resources，新版 setuptools 已移除

- 现象：`clip/clip.py:6` 的 `from pkg_resources import packaging` 导入失败。
- 当时的做法：`uv pip install --python <venv>/bin/python "setuptools<81"`。
- 避免办法：老项目依赖 `pkg_resources` 时固定 `setuptools<81`；该 venv 没有 pip，一律用 uv 安装。

### 1.10 VBench 的 evaluate() 返回 None，必须读结果文件

- 现象：日志里打印 `RESULTS: null`，看起来像失败。
- 原因：`VBench.evaluate()` 没有返回值，结果写在 `output_path` 下的 json。
- 避免办法：调用后读 `*_eval_results.json`，不要依赖返回值。

### 1.11 WSL 里的 nohup 进程随 ssh 断开被杀，/tmp 跨会话丢失

- 现象：再次连上时 `bash: /tmp/smoke-final.sh: No such file or directory`。
- 当时的做法：脚本放家目录的持久路径，用前台 ssh 加 `ServerAliveInterval=30` 保持连接，由本机后台任务维持。
- 避免办法：远端长任务不要依赖 nohup 与 /tmp；脚本放持久目录，用 `setsid` 或 systemd-run，或者保持前台连接。

## 二、H3 训练与数据

### 2.1 手写 --blocks_to_swap 0 导致第 0 步显存不足

- 现象：`torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 440.00 MiB. GPU 0 has a total capacity of 23.52 GiB of which 424.38 MiB is free... this process has 22.67 GiB memory in use.`
- 原因：日志写明 `[precision] Auto plan: int8, block swap 0 (chosen from the checkpoint, not from free VRAM, because Blocks Swap is set to 0 rather than Auto...)`。写死 0 让 int8 底座 21GB 全量常驻，规划器不再参与。
- 当时的做法：改 `--blocks_to_swap -1`，规划器选 `nf4, blocks_to_swap=40`，并给出理由「too tight even for streamed int8 — 4-bit parks 40 blocks against int8's 40」，峰值 11.7GB 跑通。
- 避免办法：H3 训练一律让规划器选换块数，不要手写；手写时先看它给的理由串再决定。

### 2.2 两个 -vf 参数后者覆盖前者，输出仍是 30fps

- 现象：训练器报 `ClipRejected: 5000_0_4938756.mp4: 30 fps, but MiniMax H3 runs at 24`。
- 原因：脚本写成 `-vf fps=24 -vf scale=W:H`，后一个 `-vf` 覆盖前一个，帧率设置丢失。
- 当时的做法：合并成单个 `-vf "fps=24,scale=W:H:flags=bicubic"`。
- 避免办法：ffmpeg 的多个滤镜合并到一个 `-vf`，用逗号串联；转换后用 ffprobe 或 OpenCV 断言帧率与帧数。

### 2.3 短素材在 24fps 下凑不满 73 帧

- 现象：期望 73 帧，实际得到 70、58、35、29 帧。
- 当时的做法：加 `-stream_loop -1` 循环输入，配合 `-frames:v 73` 与 `-t 73/24` 截断，11 段全部精确 73 帧。
- 避免办法：转换脚本末尾断言「帧率 24、帧数落在 17n+5 网格、宽高是 32 的倍数」，不满足就报错而不是继续。

### 2.4 73 帧对应 22 个 latent 帧，不是 19

- 现象：一次喂全部帧会得到 19 个 latent 帧，而且不报错。
- 原因：H3 的 latent 时钟是 (1,4,4,4,4)，73 = 17×4+5，要按 4 组 17 帧（每组 5 个 latent）加最后 5 帧（2 个 latent）分组编码，合计 22。VAE 的 `encode_clip` 按这个规则分组。
- 避免办法：核对缓存产物的 latent 帧数是否符合「帧数除以 4 向下取整再加组数」的规则；不要跳过 `encode_clip` 直接整段编码。

### 2.5 768p 的 VAE 编码需要约 53GiB，缓存被自动降分辨率

- 现象：日志出现 `WARNING ... needs more VRAM than the 23.6 GB free can encode — caching it at 800x448 instead`，6 段视频按 800×448 缓存。
- 后果：73 帧与 124 帧两档落在同一个分辨率桶（0.36MP），帧数变量的对比不受分辨率混淆，但分辨率维度无法在 24GB 卡上探索。
- 避免办法：缓存阶段读警告并把实际分辨率写进实验记录；要更高分辨率只能换更大显存的卡。

### 2.6 训练日志被 tail 缓冲，训练期间看不到任何输出

- 现象：训练跑了一小时，日志文件一直不增长，只能靠 GPU 利用率判断还活着。
- 原因：启动脚本写成 `... 2>&1 | tail -250 | tee -a LOG`，tail 要等输入结束才输出。
- 避免办法：日志直接重定向到文件（`> LOG 2>&1`），需要看时另开一个 `tail -f`；不要用 tail 做中转。

### 2.7 链路脚本用相对路径调评分脚本，静默失败

- 现象：M2 到 M6 都渲染出了 13 个 mp4，但没有 `clip_scores.json`，链路却继续往下跑。
- 原因：`eval_clip.py` 实际在 `${FIZGIG_ROOT}/repo/` 下，脚本用裸相对名调用、当时工作目录是工作根，报 `can't open file '/mnt/vdb/fizgig/eval_clip.py'`；该行 `2>&1` 吞掉错误、函数没检查返回码，于是静默跳过。
- 当时的做法：改绝对路径 `${FIZGIG_ROOT}/eval_clip.py` 与 `${WORK}/render_cell_eval.py`；对已完成的格用幂等的 `score_missing.py` 补评分。
- 避免办法：脚本里一律写绝对路径（或基于脚本自身位置的路径）；每个关键步骤检查返回码，失败就停；不要把 stderr 吞掉。

### 2.8 preview_worker 必须在仓库目录下运行

- 现象：`ModuleNotFoundError: No module named 'fizgig'`。
- 原因：包以仓库根为导入根，工作目录不对就找不到。
- 避免办法：启动前 `cd ${FIZGIG_ROOT}/repo`，或用 `PYTHONPATH` 显式指定。

### 2.9 预览不写 mp4，只写 jpg 帧

- 现象：预览目录里只有 PNG 和 `.clip/fNNN.jpg`，没有 mp4。
- 原因：`driver.save_preview` 只在结果里带音频波形时才写 mp4；我们的数据丢了音轨，所以只有帧。
- 当时的做法：自己写脚本读每第 2 帧的 jpg，每张写 2 帧，用 imageio_ffmpeg 编码成 24fps 的 mp4，再用 OpenCV 断言 24fps、24 帧、768×1376。
- 避免办法：预览产物要显式校验是不是真视频（帧率、帧数、编码），不要看到有图就认为完成。

### 2.10 预览帧数被自动限制到 22

- 现象：请求更多预览帧，实际只出 22 帧。
- 原因：`fizgig/minimax/driver.py:176-190` 在换块数大于 0 且显卡不小于 20GB 时把 clip 预览帧数限制为 22。
- 避免办法：预览帧数受硬件与换块策略约束，需要长预览时改走独立渲染脚本。

### 2.11 白鞋预览被误判为训练失败

- 现象：sneaker LoRA 预览出来是全白球鞋，第一反应是训练没学到颜色。
- 原因：数据集自带的示例提示词只有触发词（`sks sneaker on a wooden table`），而每张图的 caption 里写了薄荷绿、薰衣草紫、钢蓝、黄条纹。用带颜色的完整 caption 渲染，颜色就出来了。
- 避免办法：判断训练是否失败之前，先用与 caption 同口径的提示词渲染一次；把「提示词缺词」与「训练失败」分开。

### 2.12 用 SD1.5 图像模型做实验被当成视频进度

- 现象：用户质问「H3 是视频模型 为什么你能训练出图片来」。
- 原因：把图像 LoRA 的产物与 H3 视频线混在一起讲，交付里没有写清底座模型。
- 避免办法：每个实验必须记录底座模型、机器、产物路径；图像模型产物不得作为视频进度；AGENTS.md 已写死这条。

## 三、控制面与工程

### 3.1 自动预算选中的量化与换块没传到编译

- 现象：规划显示可行，编译出来的训练命令却按原始配置，等于规划结果白算。
- 原因：`plan()` 内部算了最优候选，但没有把生效配置回传给编译层。
- 当时的做法：新增 `resolve_config()` 返回（生效配置，显存计划），编译层用生效配置重新校验并生成 argv，同时发一条 `I_AUTO_BUDGET_APPLIED` 说明。
- 避免办法：任何「规划阶段做了选择」的功能，都要有明确的回传通道，并在日志里写清选了哪个、原来是什么。

### 3.2 边缘配方守卫只认 INT8，自动搜索选了 NF4 后被拒

- 现象：8GB 卡上 H3 规划可行，编译报 `E_H3_VRAM_LOW`。
- 原因：守卫的判定条件写死为 INT8，而自动搜索会把更省显存的 NF4 选进来。
- 当时的做法：把守卫改成按量化档集合判断（FP8、INT8、NF4 都算边缘档），并补 4 个测试覆盖各档。
- 避免办法：守卫条件不要写死单个枚举值，要跟着搜索空间一起扩展；新增候选时同步检查所有守卫。

### 3.3 engine 子进程写不了家目录下的运行目录

- 现象：`POST /api/runs` 返回 201 但运行失败，`ensure_run_dirs` 建目录报 `PermissionError: [WinError 5] Access is denied: '.supertuner\\runs\\...\\output'`。
- 原因：由 uv 派生的 Python 子进程写根只在工作区，node 父进程能写家目录但子进程不能。
- 当时的做法：用 `SUPERTUNER_RUNS_DIR` 把运行目录指到工作区，`HF_HOME` 也指到工作区。
- 避免办法：子进程会写到的目录一律放在工作区内，通过环境变量配置，不要默认写家目录。

### 3.4 tempfile 找不到可用临时目录

- 现象：`No usable temporary directory found in [...]`。
- 原因：候选目录全部不可写。
- 避免办法：给子进程显式设置 `TMPDIR`、`TEMP`、`TMP` 到一个确定可写的目录。

### 3.5 Fastify 报 invalid request body

- 现象：前端提交带 body 的请求返回 400。
- 原因：`request()` 没带 `Content-Type: application/json`。
- 避免办法：统一在请求封装里补上 Content-Type；接口测试覆盖带 body 的路径。

### 3.6 Windows 默认显存分配器造成约 1.7GiB 的假性显存不足

- 现象：8GB 卡上小模型训练报显存不足，实际占用远低于上限。
- 当时的做法：`configure_cuda_allocator()` 在 Windows 下追加 `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`。
- 避免办法：Windows 上跑 PyTorch 先设置该环境变量；遇到可疑的显存不足先看实际占用。

### 3.7 engine 虚拟环境里的 pytest 入口不可用

- 现象：`engine/.venv/Scripts/pytest.exe` 报 `ModuleNotFoundError: No module named '_pytest'`。
- 避免办法：一律用 `uv run --project engine python -m pytest`，不要直接调 pytest.exe。

### 3.8 共享缓存文件锁导致三个测试失败

- 现象：`test_native_data` 与 `test_native_preference` 三个用例报 `PermissionError: [WinError 5] Access is denied`，锁在 `C:\Users\jaggar\.cache\huggingface\datasets\*.lock`。
- 原因：HuggingFace datasets 共享缓存的文件锁在 Windows 上被占用。ACL 诊断脚本判定不是权限问题（当前用户对该目录与祖先都有完全控制权）。
- 避免办法：这几个用例单独跑或串行跑；用独立的 `HF_HOME` 隔离缓存；把这三个用例标成环境相关，不计入回归结论。

## 四、实验方法与判断

### 4.1 用绝对 CLIP 分数判断好坏

- 现象：CLIP self_cosine 约 0.32，看着很低，一度怀疑训练无效。
- 原因：CLIP vit-base-patch32 的文本图像相似度绝对值本身就在 0.3 附近，不同提示词之间差异（0.2952 到 0.3689）远大于不同配置之间的差异（0.0059 以内）。
- 避免办法：只看同一提示词集下的相对差与配对胜负，不用绝对值下结论；报告里写清分数的取值范围与噪声量级。

### 4.2 在固定步数预算下比较数据量

- 现象：3 段、9 段、30 段三格在 200 步预算下 CLIP 几乎一致（极差 0.0027）。
- 原因：步数固定时，数据越多每段被看的次数越少（3 段每段 67 轮、30 段每段 7 轮），总梯度步数没变。
- 避免办法：比较数据量要按「每段看够同样轮数」或「总步数按数据量放大」设计，否则测的是轮数而不是数据量。

### 4.3 缺少同条件对照就宣称更快

- 现象：本训练器单卡单步 12.2 秒（73 帧）与 23.1 秒（124 帧），但没有任何其他训练器在同卡同数据下的数字。
- 避免办法：要宣称速度优势，必须装对方训练器、跑同一份数据、同一步数，记单步耗时与峰值显存；没有对照就只报自己的数字。

### 4.4 盲评分数大部分是无效项

- 现象：盲评统计里 R1 多数对是「无效」，胜出率算不出来。
- 原因：评分只完成了极少数对，未完成的对被当成无效。
- 避免办法：盲评开始前确认评分页能导出完整 CSV，统计脚本先检查有效率，有效率过低直接报「未完成」而不是给出胜出率。

## 五、协作与流程

### 5.1 同一件事重复派给多个子代理

- 现象：早期五个调研子代理全部失败且没有落盘，重复消耗时间。
- 原因：子代理各自遇到网络抓取被拦截（SSRF、504），没有统一的取证办法。
- 避免办法：派发前先由 lead 确认取证通道（本机 curl 走代理）可用；子代理交付必须写清文件路径与行数，lead 逐一核对存在性。

### 5.2 文档与代码不一致

- 现象：AGENTS.md 里写的 venv 路径与远端实际路径不同；资产表写「VBench 已装好」而实际已被删除。
- 避免办法：AGENTS.md 增加「资源快照约定」，进入需要 GPU 或磁盘的阶段前先跑一次快照并更新资产表；文档与代码在同一提交里改。

## 六、待补记录

### 5.3 门禁只写在一处不够

- 现象：H3 许可确认只写在 server 的 POST /api/runs，CLI 直接 compile 时没有记录许可，也能生成训练计划。
- 解决：把许可门禁放进 compiler.validate_spec，编译器是所有调用方共用的入口；server 原有门禁保留作为用户请求层的早拒绝。
- 附带修复：把矩阵实测的帧数网格、时长范围、分辨率上限写成 Fizgig 后端编译检查。分辨率超限只警告，因为 Fizgig 会自己降缓存分辨率；帧数网格错误拒绝，因为训练器第一步就会拒绝。
- 避免办法：凡涉及「能否编译」的规则，优先写 compiler；server 只负责接口形态与请求层提示。

### 5.4 测试辅助函数不要偷偷塞配置字段

- 现象：给视频测试辅助函数增加 licence_ack 参数时，最初没有把它从 RunConfig 关键字参数中弹出，导致构造 RunConfig 报未知字段。
- 解决：辅助函数显式 pop licence_ack，再单独构建 RunSpec.licence_ack；默认给门禁家族附许可确认，只有验证拒绝行为时才传 None。
- 避免办法：测试辅助函数接收的自定义字段必须先从 config_kw 中取出，再构造 RunConfig。

## 六、待补记录

- musubi 同条件速度对照的最终完整日志（800x448 的 200 步训练已在跑，结果以完整日志为准）。
- VBench 六维分数与 CLIP 分数的相关性（已有四格数据，尚未做相关分析）。
- 盲评完整评分的结论（当前有效率过低）。
