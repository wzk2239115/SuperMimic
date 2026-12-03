# SuperMimic-Q1

基于 PyTorch、MuJoCo 和 MuJoCo Warp 的 Q1 V3 全身动作跟踪训练。
支持单卡、多卡、从零训练、检查点续训、指定动作播放和整段录像。

方法参考 [SuperMimic 论文](https://arxiv.org/abs/2610.28480)，代码独立实现。
当前为研究版本，动作跟踪质量仍在验证。

## 安装

Python 3.13。Linux 使用 NVIDIA CUDA，Apple Silicon 可使用 CPU MuJoCo 和 MPS。

```bash
git clone https://code.iqiyuan-robot.com/sw/SuperMimic-Q1.git
cd SuperMimic-Q1
uv sync --python 3.13 --group dev
uv run --no-sync supermimic --help
```

以下命令在仓库根目录执行。首次 `uv sync` 会下载依赖，完成后再启动训练。
后续命令使用 `--no-sync` 复用已安装的环境。
启动器默认将编译缓存放在本机 `/tmp`；可用 `--compiler-cache-dir` 指定目录。

录像另需安装 FFmpeg；CPU 无屏渲染需要 OSMesa：

```bash
sudo apt-get install ffmpeg libosmesa6
```

## 资产与数据

机器人资产与动作数据集均为本地自备，不随源码分发（`assets/` 与 `*.npz`
已在 `.gitignore` 中忽略）。仓库约定的本地布局如下。

### 机器人资产（Q1 V3）

```text
assets/q1_v3/xml/q1_v3_mc.xml          # 训练/仿真用 MuJoCo 模型
assets/q1_v3/xml/q1_v3.xml             # 基础模型
assets/q1_v3/xml/q1_v3_full_range.xml  # 全关节活动范围
assets/q1_v3/meshes/*.STL              # 24 个连杆网格
assets/q1_v3/urdf/q1_v3*.urdf
assets/q1_v3/config/joint_names_*.yaml
```

### 动作数据集

三套动作库，均为 `.npz`，按动作类别分子目录：

| 数据集 | 子目录（片段数） | 合计 |
|---|---|---:|
| `datasets/motion_amass` | complex 588 · simple 914 · singularity 78 · unreasonable 414 | 1994 |
| `datasets/motion_lafan` | complex 39 · simple 4 · singularity 12 · unreasonable 21 | 76 |
| `datasets/motion_yuanke` | spc_base 27 · zk_base 12 · zk_base2 18 · zw_base 19 | 76 |

每个 `.npz` 的字段：

| 字段 | 内容 |
|---|---|
| `fps` | 采样帧率（amass ≈29.7，lafan/yuanke 为 30） |
| `root_pos` | `[T,3]` 根位置 |
| `root_rot` | `[T,4]` 根旋转四元数 |
| `dof_pos` | `[T,D]` 关节角，`D=24`（amass、lafan）或 `22`（yuanke） |
| `local_body_pos` | `[T,B,3]` 各连杆局部位置，可为空 |
| `link_body_list` | `B` 个连杆名称，可为空 |

含空字段（`local_body_pos`/`link_body_list`）的文件需用
`np.load(path, allow_pickle=True)` 读取。

筛选动作：

```bash
uv run --no-sync supermimic filter   --xml assets/q1_v3/xml/q1_v3_mc.xml   --motion-dir datasets/motion_lafan --output-dir logs/data_screening   --workers 8 --sample-hz 10
```

## 八卡从零训练

```bash
cp configs/q1-fresh.example.toml configs/local-train.toml
# 编辑 robot_xml、motion_dir 和新的 output_dir
uv run --no-sync supermimic launch --config configs/local-train.toml --gpus 8 --dry-run
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 uv run --no-sync supermimic launch --config configs/local-train.toml --gpus 8
```

该配置从第 0 轮初始化，训练 250000 轮，开启编译、参考缓存和整段 CUDA graph。
环境数和 batch 都是全局总量，按 GPU 数量均分。

| 配置 | `num_envs` | `model_batch_size` | `policy_batch_size` |
|---|---:|---:|---:|
| 八卡示例 | 8192 | 4096 | 4096 |
| 单卡起步 | 1024 | 512 | 512 |

## 单卡从零训练

```bash
cp configs/q1-fresh-single.example.toml configs/local-train-single.toml
# 编辑 robot_xml、motion_dir 和新的 output_dir
uv run --no-sync supermimic launch --config configs/local-train-single.toml --gpus 1 --dry-run
CUDA_VISIBLE_DEVICES=0 uv run --no-sync supermimic launch --config configs/local-train-single.toml --gpus 1
```

单卡配置使用 1024 环境、model/policy batch 各 512，默认输出到
`logs/q1_fresh_single`。单卡和八卡使用同一训练实现及随机域。

建议在独立 tmux 终端运行。训练配置、逐轮日志、TensorBoard 和检查点保存在
`output_dir`。查看训练记录：

```bash
uv run --no-sync supermimic monitor --run-root logs/q1_fresh
```

## 续训

复制训练配置，保留资产、数据和训练参数，改用新的输出目录并加入：

```toml
resume = "../logs/q1_fresh/checkpoint_5000.pt"
output_dir = "../logs/q1_resume"
iterations = 250000
```

使用相同 GPU 数量启动。搬运检查点时，保留主 `.pt` 及其对应的完整 `.ranks`
目录。`iterations` 是累计训练目标。

## 选择动作播放

```bash
uv run --no-sync supermimic play   --checkpoint logs/q1_fresh/checkpoint_5000.pt   --motion datasets/motion_lafan/complex_motion/run1_subject5.npz   --viewer on
```

省略 `--motion` 时，可用 `--motion-index 0` 选择训练动作。
`--speed 0.5` 半速，`--loops 3` 循环；无显示器时保存轨迹：

```bash
uv run --no-sync supermimic play   --checkpoint logs/q1_fresh/checkpoint_5000.pt   --motion datasets/motion_lafan/complex_motion/run1_subject5.npz   --viewer off --output logs/play_selected.npz
```

## 整段录像

录像使用保留全部分段的原始 LAFAN 目录，输出策略与参考并排的 MP4。

```bash
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa uv run --no-sync supermimic record   --checkpoint logs/q1_fresh/checkpoint_5000.pt   --motion-dir datasets/motion_lafan/complex_motion   --output-dir logs/video_5000 --seed 0
```

每 5000 轮自动抽取一整条录像：

```bash
uv run --no-sync supermimic watch-videos   --run-dir logs/q1_fresh   --motion-dir datasets/motion_lafan/complex_motion --interval 5000
```

使用 NVIDIA GPU 无屏绘图时，可为 watcher 添加 `--render-device 0`。

## CUDA 单卡与八卡对照

`configs/cuda-bench.example.toml` 用仓库自带的模型与一条固定参考动作跑 30 轮。环境数和批量是全局总量，两次运行保持一致。先确认 CUDA 能看到 8 张卡，再分别启动：

```bash
nvidia-smi -L
nvidia-smi topo -m
uv sync --python 3.13 --no-dev
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count()); assert torch.cuda.device_count() >= 8'
RUN_TAG=$(date +%Y%m%d-%H%M%S)
for CARDS in 1 8; do
  .venv/bin/supermimic launch --config configs/cuda-bench.example.toml \
    --gpus "$CARDS" --output-dir "logs/a6000-${RUN_TAG}-${CARDS}gpu" || break
done
```

比较两个输出目录里的 `throughput.json` 和 `metrics.jsonl`。短测先验证兼容性和固定工作量下的扩展效率，下一步可为多卡调大总环境数并按同一动作的跟踪效果评估收益。

### A6000 八卡后续短测

`cuda-bench-scale.example.toml` 将全局仿真环境从 1024 增至 4096，保持学习批量不变。
`cuda-bench-graph.example.toml` 保持原短测全局规模，同时启用 Inductor 和想象 rollout 的 CUDA Graph。
两套配置分别与原八卡报告对比。首次编译与捕获的耗时记录在首轮 `update_seconds`，后 15 轮各阶段均值在 `throughput.json`。

### A6000 八卡长训

`configs/a6000-8gpu.example.toml` 针对单机 8 张 A6000。每卡 512 个仿真环境，世界模型和策略批量各 256。MLP 使用 BF16，优化器使用 CUDA fused Adam。策略的 32 步 rollout 与反向传播使用 CUDA Graph，默认关闭 Inductor 编译，避免每个 rank 在起步时编译整套内核。第一次捕获时终端会显示 `Capturing the actor CUDA Graph (eager)` 和 `Actor CUDA Graph ready`。

先用 `configs/a6000-8gpu-perf.example.toml` 跑 12 轮。它使用相同的训练规模，记录最后 8 轮的阶段耗时。确认性能后再使用长训配置。

用下面的命令从零开始，继续复用容器的 CUDA PyTorch 环境：

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
.venv-a6000/bin/python -m supermimic launch \
  --config configs/a6000-8gpu.example.toml --gpus 8 \
  --output-dir "logs/a6000-train-$(date +%Y%m%d-%H%M%S)"
```

默认从 Yuanke 动作库选 16 段动作。只训练某一段舞时，把配置复制到同一目录并修改 `motion_dir`、`motion_pattern` 和 `max_motions`。首次运行确认首轮捕获成功，并用后续训练日志中的阶段耗时、仿真步数和显存余量调优。本配置的八卡实测应在目标服务器完成。

### 逐卡诊断与采样规模

`a6000-8gpu-diag-4096.example.toml` 和 `a6000-8gpu-diag-8192.example.toml` 各跑 12 轮，只改变环境数量。
末 8 轮的实际步数和耗时用于 `throughput.json` 中的 `env_steps_per_second`。
`rank_performance.json` 保存每卡采集、世界模型、策略耗时和 CUDA 分段计时，以及 PyTorch 峰值显存和采样时观察到的最小设备空闲显存。
CUDA stream 时间可能包含等待和空闲，不能当作 CUDA 核函数运行时间之和。诊断不会在每个子段单独调用设备同步。

### 复用已有 PyTorch 的 CUDA 容器

对于已提供 CUDA 版 PyTorch 的容器（例如 Python 3.12 和 CUDA 12.8 的 NVIDIA 镜像），可以使用容器内的 Python 和 PyTorch，从源码启动。以下安装只写入当前仓库里的虚拟环境。

```bash
python3 -m venv --system-site-packages --without-pip .venv-a6000
python3 -m pip --python "$PWD/.venv-a6000/bin/python" install -r requirements-cuda-container.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
.venv-a6000/bin/python -c 'import torch, numpy as np, mujoco, mujoco_warp, warp; print(torch.__version__, torch.version.cuda, torch.cuda.device_count()); assert torch.cuda.device_count() >= 8; print(torch.from_numpy(np.zeros(1, dtype=np.float32)).cuda())'
```

使用这个环境跑上面的 CUDA 短测时，将命令中的 `.venv/bin/supermimic launch` 换成 `.venv-a6000/bin/python -m supermimic launch`。

## Apple Silicon 训练

在 M4 Pro / 48 GB Mac 上可用 `configs/mac-m4-pro-mps.example.toml`。MuJoCo、动作采集和经验回放使用 CPU，世界模型、策略和价值网络在 MPS 上更新。启动器的 `--gpus 1` 表示单进程，设备由配置中的 `device = "mps"` 选择。

```sh
uv sync --python 3.13 --no-dev
cp configs/mac-m4-pro-mps.example.toml configs/mac-local.toml
.venv/bin/supermimic launch --config configs/mac-local.toml --gpus 1
```

配置使用 128 个仿真环境和 2048 批量。每次新运行使用新的 `output_dir`。续训时设置 `resume` 为检查点路径，同时保留对应的 `.ranks` 目录，并将 `iterations` 设为累计目标轮数。各阶段耗时和 MPS 驱动内存会在指定轮次写入 `metrics.jsonl`。策略阶段还会记录参考数据准备、想象 rollout、策略反向传播、价值目标计算和价值网络拟合的耗时。Mac 配置启用 `time_major_rollout`，在进入循环前一次性排列参考张量，减少每步复制。

在该机 1024 批量对照中，MPS 每轮采集、模型和策略阶段合计约 1.83 秒，CPU 约 3.24 秒。MPS 在 2048 批量时约 2.65 秒，4096 批量时约 6.04 秒。2048 在这组测试中每秒处理的策略样本最多，驱动报告内存约 11 GiB；4096 约占 22 GiB。小批量或当前进程无法访问 Metal 时，可以使用 `configs/mac-m4-pro.example.toml` 的 CPU 配置。

### 网页动作预览

启动新训练时加 `--webui`。训练已经在跑时，可在另一个终端启动独立预览：

```sh
.venv/bin/python -m supermimic preview --run-dir logs/mac_m4_pro_mps_train
```

打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。左侧播放参考动作，右侧播放策略在 MuJoCo 中的实际表现。底部标记首次失稳时间和跟踪误差。默认使用固定的第一条动作，回放前 6 秒，并随新检查点更新。可用 `--motion-index`、`--seconds` 和 `--port` 调整独立预览。回放需要 FFmpeg，Apple Silicon 使用虚拟环境里的 `mjpython` 渲染。TensorBoard 可单独用 `tensorboard --logdir <运行目录>/tensorboard` 打开。

## 开发

```bash
make check
make test
uv build
```

其他导入、评测和参数入口见 `uv run --no-sync supermimic --help`。
代码采用 [MIT License](LICENSE)，依赖与来源见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## Q1 一句话地形训练（A6000 × 8）

在已有 `.venv-a6000` 的服务器仓库中，用一句话选择任务。启动器会创建独立工作树、后台运行，并打印日志路径。

```bash
git fetch origin codex/q1-terrain && git show FETCH_HEAD:tools/start_q1_terrain.sh | bash -s -- FETCH_HEAD 'Q1 上下楼梯，跑上和跑下草坡，最后用没见过的混合路线验收。'
```

同一版本、句子和参数对应同一输出目录。再次执行可以从最近一次保存的模型和优化器继续，仿真环境从新的回合开始。默认训练预算为 8 小时，每张卡运行 256 个 Q1 仿真实例，八卡同步更新同一个 PPO 策略。训练每 200 次更新更换单项路线，每 50 次更新保存一次策略。运行目录中的 `recipe.json` 记录本次指令、任务定义和验收标准。

目前支持上楼梯、下楼梯、跑上草坡和跑下草坡，可用中文组合选择。默认使用本地语法解析。自由措辞可在命令末尾加 `--llm`，并配置 `Q1_TASK_LLM_URL`（完整的 chat-completions 服务地址）、`Q1_TASK_LLM_MODEL` 及服务需要的 `Q1_TASK_LLM_KEY`。这个选项会把任务句子发给配置的服务。也可以在对应版本的工作树直接运行 `python -m supermimic terrain --spec task.json --run-dir logs/my-terrain`，其中任务定义可以写成：

```json
{"skills":["stairs_up","stairs_down","grass_up","grass_down"],"stairs_speed":0.35,"run_speed":0.95}
```

草坡采用分段坡度、摩擦和接触柔度近似。策略读取关节与 IMU 信息、路线指令和仿真的局部地面高度。混合测试从新种子生成直线连续路线，重排所选地形，各段之间连续行进。原生 CPU MuJoCo 用冻结策略在每条路线上只试一次，分段检查速度（目标的 72% 至 145%）、完整通行、草坡跑动时的腾空与交替支撑，终点要求双脚着地停稳 1 秒。默认 24 条路线、至少 20 条成功通过验收。详见 `mixed-test.json` 的逐段结果和 `mixed-route-000.gif` 的第一条测试回放。

## Q1 起身训练短测（A6000 × 8）

从仓库已有的 50 Hz LaFAN 轨迹取三段起身窗口。准备脚本用 MuJoCo 计算静态地面距离，并抬高穿地帧的根部。参考目录的 `report.json` 记录原始帧号和抬高量。此处理只修正静态地面穿透，片段只用于验证训练链路。

在这个分支自己的工作树根目录执行，`PY` 指向服务器原有的训练环境：

```bash
PY=/home/jovyan/h800fast/wangzekai/SuperMimic-a6000/.venv-a6000/bin/python
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
REF=logs/q1-recovery-smoke-references
test -f "$REF/report.json" || "$PY" tools/prepare_q1_recovery_smoke.py
OUT="logs/q1-recovery-smoke-$(date +%Y%m%d-%H%M%S)"
"$PY" -m supermimic launch --config configs/a6000-8gpu-recovery-smoke.toml \
  --gpus 8 --output-dir "$OUT"
```

预设做最多 12 次更新。启动后，部分环境从参考片段第 0 帧重置，其余仍用原有课程采样。短测的输出是日志、参考生成报告和 checkpoint。

同一分支的 `supermimic motion-tokenizer train|encode|decode` 提供 UniAct 风格的离线
Q1 FSQ 编解码，用于比较原轨迹和解码参考。在线按实测姿态选择 token 与多倒地姿态的
恢复训练需要后续实验。

### 生成倒地重置起点（MuJoCo CPU）

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs/q1-recovery-starts
python tools/generate_q1_recovery_starts.py --seed 0 --per-mode 8 \
  --output logs/q1-recovery-starts/train.npz
python tools/generate_q1_recovery_starts.py --seed 1 --per-mode 8 \
  --output logs/q1-recovery-starts/heldout.npz
```

仰卧、俯卧、左侧卧、右侧卧、深度折叠各生成相同数量的起点。每个候选在平地仿真中
自由沉降 2 秒，并按最终姿态、接触、速度、限位及穿透量筛选。`qpos` 和 `qvel`
使用具名 Q1 XML 的原始 MuJoCo 顺序，根部四元数是 WXYZ；NPZ 同时记录仿真接触连杆和
资产摘要。这些文件是状态库，供独立恢复环境重置与评估使用。常规参考跟踪训练的
`motion_dir` 应继续指向带时间顺序的轨迹文件。

### 独立起身 PPO

`supermimic recovery-train` 从起点库初始化仿真，依次采样近直立、近直立与低蹲、
全部姿态三组起点。用生成脚本的 `--include-curriculum` 在原五类起点之外加入双脚
接触的直立和低蹲起点。演员读取关节、IMU 和上一时刻命令，输出有界的关节目标增量。
训练时可用仿真的高度和接触。动作目标经过 XML 关节限位和模拟器扭矩限制。
`--balance-imitation` 可先模仿仿真中的直立平衡教师，再用 PPO 更新。

`supermimic recovery-eval` 逐类统计独立起点上的成功率。默认在 50 Hz 下连续满足
双脚接地、姿态接近直立、其它连杆离地、低速度 100 步（2 秒）才算成功。
固定步数课程是初版设置，正式长训前查看独立评估中的最长站立时间。恢复检查点只保存
策略和优化器，`--resume` 使用原起点库并从新的一批仿真环境继续。

首轮 8 卡短测在 Linux 容器中运行，使用已有的训练 Python：

```bash
bash tools/run_q1_recovery_8gpu.sh /path/to/your/a6000/venv/bin/python
```

脚本用训练与评估的不同随机种子，跑最多 16 次更新，然后在 CPU 上对独立起点评估。
输出包含 checkpoint、训练日志以及 `eval.json`。当前任务训练的是连续控制基线，
它可用于获取成功短片段，为后续按反馈选择离散动作 token 提供对照。

直立探索噪声的对照可以从同一 checkpoint 和起点库续训，设置 `--fixed-action-std 0.05`。
这样 PPO 采样及更新都使用固定的高斯标准差；确定性评估保持原验收条件。
`recovery-eval --balance-handoff` 是可选仿真对照。策略先自行进入高位双脚支撑，
然后踝部闭环控制器可接手稳住，逐类记录实际发生交接的回合数量。

### 直立和低蹲纠偏蒸馏

`recovery-distill` 用支持姿态的仿真教师给策略偏离后的状态重新标注动作。每轮逐步降低
教师参与比例，同时保留最初的教师数据和近期纠偏数据。`recovery-eval` 默认只运行
蒸馏后的策略，验收条件仍为双脚接触和连续站稳 2 秒。倒地五类未纳入该蒸馏任务。

复用原短测生成的训练起点库与独立起点库（包括直立和低蹲），可直接在 CPU 运行：

```bash
RUN=logs/q1-recovery-ppo-smoke.DzTg8b
OUT=logs/q1-recovery-distill
XML=assets/q1_v3/xml/q1_v3_mc.xml
python -m supermimic recovery-distill --robot-xml "$XML" \
  --starts "$RUN/train.npz" --output-dir "$OUT" --rounds 16 --save-interval 4
python -m supermimic recovery-eval --robot-xml "$XML" \
  --starts "$RUN/heldout.npz" --checkpoint "$OUT/distill_8.pt" \
  --output "$OUT/eval-8.json" --num-envs 16
```

蒸馏训练的 `mixed_rollout_*` 是含教师干预的采集计数，用独立评估报告策略成功率。

### 仰卧到稳定低蹲与动作分段

可以为 PPO 单独指定 `--goal crouch --start-class face_up --stand-steps 5`，
把连续 5 个 50 Hz 控制步处于稳定低蹲作为目标。门槛同时检查躯干朝向、骨盆高度、
双膝弯曲、速度及双脚接地。短暂抬高骨盆或手仍在地上都不算通过。

`tools/probe_q1_crouch_handoff.py` 接收具名 50 Hz 参考轨迹 `--motion` 或低蹲
checkpoint `--prefix-checkpoint`，到达门槛后在同一个仿真世界切换到
`--checkpoint` 指定的起身策略。交接保留真实物理姿态、速度和前一关节目标。
脚本分别报告低蹲交接次数与后续连续站稳两秒的次数。

`recovery-eval --record-success-dir <new-dir>` 保存通过验收的完整仿真轨迹及
首个持续达标的控制步。报告的 `dynamic_token_slots_at_25hz` 是按每两步一槽
计算的动态段预算。若用现有 FSQ 编码器得到同样的帧数口径，裁剪时从第一次控制后的
帧开始，保留到首个持续达标帧。保存的完整轨迹还包括稳定验收段。

### 深蹲移重与交接验证

```sh
bash tools/run_q1_deep_support_8gpu.sh /path/to/your/a6000/venv/bin/python
```

脚本从双脚已支撑的深蹲开始训练。起点包含仿真姿态、速度和上一拍关节目标，
按 0.18–0.36 m 的目标深度分十档。训练奖励用质心和速度引导重心转移，
通过交接仍需连续满足双脚接地、骨盆高度、关节角度和速度门槛。
`eval.json` 的 `per_depth_band_m` 报告不同随机种子的起点在每一档的通过次数。
从地面进入双脚支撑以及交接后的站稳需要分别验证。

### 用示范校准深蹲起身控制

命令在 CPU 上运行，沿用深蹲实验生成的 `train.npz` 和 `heldout.npz`。

```sh
python -m supermimic recovery-deep-distill \
  --robot-xml assets/q1_v3/xml/q1_v3_mc.xml \
  --starts /path/to/train.npz --heldout /path/to/heldout.npz \
  --output-dir /path/to/new/deep-distill-run
```

示范从已平衡的深蹲开始，逐段升高骨盆，并在同一个仿真中连续站立。
训练从示范拟合脚踝的倾角和角速度反馈，执行时分段计划提供关节参考。
评估沿用训练库的关节参考和分段计划，只从留出库读取仿真起点。
`eval.json` 分别记录示范控制器与拟合控制器在留出起点的结果。
通过条件包括全程双脚接地、无其他部位触地，以及伸膝直立至少两秒。

### 倒地起身的全身轨迹搜索

```sh
bash tools/run_q1_roll_search_8gpu.sh /path/to/a6000/venv/bin/python \
  /path/to/previous/q1-deep-support-run
```

第二个目录需要已有深蹲实验的 `train.npz` 和 `heldout.npz`。脚本重新拟合固定的
深蹲起身控制器，生成两份随机倒地库。每份包含仰卧、俯卧、左侧卧、右侧卧、折叠和
其他斜倒六类，每类八个。先模拟落地并停稳，再记录姿态、速度和接触。留出库供后续
策略泛化验证，轨迹搜索使用训练库和已知翻身轨迹的三个撑手分支。

八个进程独立搜索各自起点的全身关节目标与运动节奏，沿用模拟器的关节、步长和
扭矩限制。CPU 从倒地状态重放入围轨迹。手离地后必须连续满足双脚承重、足底支撑
余量和低速条件，才从当前连续物理状态接上深蹲起身控制。脚本会尝试在稳定窗口内
接手，同时保留原轨迹连续达标的步数和结尾状态。独立复核已有候选时，可沿用
`recovery_bridge_eval` 的 `--try-early-handoff`。`eval.json` 分别报告
`basin_passed` 和 `stand_passed`，以及按倒地类别统计的结果。`traces/` 中的
50 Hz 姿态和接触序列可用于回放。每个入围轨迹针对其搜索起点，后续策略再用留出
起点测泛化。

### 从倒地轨迹的稳定低蹲接续训练

```sh
bash tools/run_q1_micro_lift_8gpu.sh /path/to/a6000/venv/bin/python \
  /path/to/q1-roll-search-run /path/to/q1-deep-support-run
```

脚本从倒地搜索的 `rank2_start1.npz` 第 0 行重放原始动作，提取连续稳定窗口的
实测仿真姿态、速度和上一拍关节目标。训练使用窗口较早的帧，复核使用留出间隔后的帧。
这两个数据集来自同一条轨迹，用来验证这一次起身的衔接。

训练沿用上一轮低蹲策略的 actor，重新初始化 critic 和优化器。中间目标是将
骨盆抬到 28–32 厘米，在双脚承重和低速条件下连续保持 15 个控制步。失去双脚接触
或有其他部位触地会结束当前训练回合。
CPU 复核从原始倒地状态连续重放到每个留出时刻，再接上新控制。通过抬升门槛的
回放继续尝试站立。`eval.json` 分别记录 `micro_lift_passed` 和 `stand_passed`，
`traces/` 保留用于三维回放的姿态。

若训练成功率上升、连续复核仍失败，可在 CPU 对比已保存的所有 checkpoint。
诊断脚本复用三个实验目录，另外在相同留出起点对比原轨迹重放与状态重置、确定性
动作与带训练噪声的动作。输出按条件统计在目标高度内仍未满足的验收项。

```sh
bash tools/diagnose_q1_micro_lift.sh /path/to/a6000/venv/bin/python \
  /path/to/q1-micro-lift-run /path/to/q1-roll-search-run /path/to/q1-deep-support-run
```

### 八卡训练 Q1 从不同卧姿起身

在八张 A6000 所在的 JupyterLab 终端用已有的训练 Python 启动。三个输入目录是此前
产生成功仰卧轨迹的实验目录，里面分别有翻身候选、抬升 checkpoint 和站立控制参考。

```sh
/path/to/.venv-a6000/bin/python -u tools/run_q1_floor_8gpu.py \
  --roll-run /path/to/q1-roll-search-run \
  --micro-run /path/to/q1-micro-lift-run \
  --deep-run /path/to/q1-deep-support-run --hours 1
```

启动器先在 CPU 上连续重放仰卧示范，通过站稳验收后导出每拍的观察和关节指令。
也可用 `--demo /path/to/demonstration.npz` 复用此前导出的示范。新策略在 50 Hz 下
使用关节位置、速度、IMU 和上一拍指令选择三个技能之一，输出 22 个关节的目标增量。
PPO 从示范中间状态和独立生成的倒地状态采样，逐渐把倒地起点占比提高到 80%。
预设使用 8 张卡、共 2048 个仿真环境，训练起点含 384 个停稳的随机卧姿。

终端会打印实验目录。首个 checkpoint 开始用独立的 12 个卧姿验证，训练进程可同时继续。
训练预算到期后按验证结果选模型，最后在另外 48 个卧姿上各运行一次。准备和 CPU 测试
另计时间。查看 `test.json` 的 `stand_passed`、`per_pose_class` 和各条 `failure`。
通过要求双脚承重、膝部伸展、骨盆超过 0.40 米、躯干直立且速度达标，连续保持 2 秒。
`test-traces/` 保存成功回放和每类的一个样例。独立测试使用 Q1 的平地 MuJoCo 模型。

#### 定位支撑到起身的失败阶段

在原训练服务器运行，参数指向包含 `learner/` 和 `test.json` 的完整八卡实验目录。

```sh
/path/to/.venv-a6000/bin/python -u tools/diagnose_q1_floor_handoff.py \
  --run-dir /path/to/q1-floor-8gpu-run
```

脚本读取已选 checkpoint 和原实验的教师权重，在 CPU 上生成 12 个新的开发用卧姿。
每个姿态各跑两次，一次全程使用训练策略，另一次在稳定支撑连续满足 10 拍时接上已有
抬升和站立控制器。两组使用同一时间预算，并从同一起点连续仿真到站稳或失败。
脚本打印的 `handoff-check-*/summary.json` 给出交接、抬升、站稳的次数和每类卧姿结果。
详情见 `baseline.json` 与 `hybrid.json`，对应的回放在 `baseline-traces/` 与
`hybrid-traces/`。后续调整后的最终成功率应再用新种子验收。

#### 八卡短训从地面进入稳定支撑

当双脚已经短暂承重、抬升控制器始终未接手时，可在八卡服务器用原实验目录启动短训。

```sh
/path/to/.venv-a6000/bin/python -u tools/run_q1_support_8gpu.py \
  --run-dir /path/to/q1-floor-8gpu-run --train-seconds 180
```

脚本继承原实验选中的动作策略，在原训练库中重放 24 个倒地起点，保存接近支撑时的
姿态、速度和上一拍关节目标，再与原始倒地起点和成功示范的前段混合训练。新目标使用
承重足底接触点构成的多边形，要求动态平衡余量至少 5 毫米，且躯干、速度、骨盆高度
和双脚承重连续 10 拍达标。八卡预设共 1024 个环境。180 秒是训练预算，准备起点、
首次编译和最终评估的实际用时取决于机器。

在新生成的六类共 12 个卧姿上，CPU 分别运行原策略和本轮最后一个 checkpoint。
两者接同一套抬升与站立控制器，使用相同时间预算和站稳判据。`comparison.json`
并列记录每组的 `handoff_triggered`、`teacher_lift_completed` 和 `stood`，
并区分缺少可用支撑面的帧与已算出余量的帧。每个样例的轨迹在本次输出目录的
`baseline-traces/` 和 `specialist-traces/` 中。
