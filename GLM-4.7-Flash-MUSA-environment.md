# GLM-4.7-Flash 训练环境变更记录

本机为单节点 8 张 MTT S5000。2026-11-30 至 12-02 的持久环境改动涉及 `${WORKSPACE_ROOT}/.venvs/ms-swift` 中的训练依赖，以及系统 Python 中从 `${TORCH_MUSA_ROOT}` 重编译安装的 `torch_musa`。基础 PyTorch 沿用系统安装。12-03 的复测数据和按单卡 500 TFLOP/s 复算的 MFU 见第 7 节。工作目录为 `${WORKSPACE_ROOT}`。

## 1. 使用这个环境

```bash
cd ${WORKSPACE_ROOT}/ms-swift
./train_glm47_flash_zero3.sh --max_steps 10
```

上面的命令使用固定训练集运行 10 步。生成方法见第 5 节。[训练入口](train_glm47_flash_zero3.sh)

### 包安装和重编译之外的改动

| 影响范围 | 本次记录 |
|---|---|
| 落盘的数据和缓存 | 生成固定训练集及长测验证集。按当时要求清理了测试 checkpoint、相应链接及匹配数据的预处理缓存。运行过程中还生成或复用了 Triton、MATE、Torch extensions 和 ModelScope 缓存。当前脚本需要实验目录中的训练 JSONL。具体数据与清理范围见第 5 节。[固定训练数据](../glm47-zero3-smoke/random-8202-seed42.jsonl) |
| 仅供构建和实验的文件 | PyTorch 补丁应用在构建用的源码副本里。VeOmni 对照有独立的源码副本、局部依赖及其编译的 token-permute 扩展。Swift Megatron 对照通过该次进程的 `PYTHONPATH` 加载 `bridge-deps` 和机器已有的 MUSA-Titan 适配，并设置 `PRETRAIN_MUSA_PATCH_AT_STARTUP=1`。DeepSpeed AutoEP 的路由与参数绑定适配也通过实验启动命令的插件参数加载。[构建补丁日志](../glm47-zero3-smoke/torch-musa-native-rebuild/source-patch.log) · [VeOmni 实验](../glm47-zero3-smoke/veomni-optimized-3Nulad/measure.sh) · [Megatron 启动脚本](../glm47-zero3-smoke/parallel-strategies-mls113/megatron.sh) · [AutoEP 启动脚本](../glm47-zero3-smoke/parallel-strategies-mls113/ds.sh) |

从留存的命令、构建日志和本机配置文件核对，未发现本轮升级驱动、固件、MUSA SDK，或改写全局 shell 环境及动态库搜索路径配置的记录。`${MUSA_HOME}` 仍指向已有的 `musa-4.3.10`。复核时，系统 torch 的四个已记录文件全部通过原 SHA-256 校验。系统级核对限于已有记录，本机没有实验前的整机文件快照。[torch 校验清单](../glm47-zero3-smoke/torch-musa-native-rebuild/torch-before.sha256)

## 2. Python 环境和系统安装

| 作用范围 | 实际改动 | 位置或依据 |
|---|---|---|
| 最初的单卡 LoRA 验证 | 在临时目录用 `pip --target …/deps --no-deps` 放入 `datasets==4.8.4`、`trl==0.29.1`，通过 `PYTHONPATH` 加载。系统的 `datasets==3.0.0` 缺少预处理所需的 `datasets.features.Json`。 | [临时运行脚本](${TMP_RUN_ROOT}/run.sh) |
| 正式训练 venv | 新建 Python 3.12.13 的 `${WORKSPACE_ROOT}/.venvs/ms-swift`，开启 `--system-site-packages`。本地安装 `datasets==4.8.4`、`trl==0.29.1`、`librosa==0.11.0`、`audioread==3.1.0`、`pooch==1.9.0`。以 editable compat 模式安装本仓库 `ms_swift==4.7.0.dev0`，`.pth` 指向此工作树。venv 自带 `pip==25.0.1`。 | [venv 配置](../.venvs/ms-swift/pyvenv.cfg) · [本地包与 editable 路径](../.venvs/ms-swift/lib/python3.12/site-packages) |
| 系统 Python | 从本机编译的 wheel 强制重装 `torch_musa`。安装位置为 `${TORCH_MUSA_SITE}`，依赖同一系统包的其他环境也会加载新版。wheel 元数据仍是 `2.9.0.post1`，运行时版本为 `2.9.0.post1+38f68e9`，仅看版本号无法区分旧二进制。 | [安装日志](../glm47-zero3-smoke/torch-musa-native-rebuild/install.log) · [运行时路径与哈希](../glm47-zero3-smoke/torch-musa-native-rebuild/native-install-check.log) |
| 系统构建辅助包 | wheel 生成后，仓库的算子扫描因缺少 `openpyxl` 退出。曾在实验目录试装，随后给系统 Python 安装 `openpyxl==3.1.5` 和其依赖 `et-xmlfile==2.0.0`。重跑 `scripts/scan_ops.sh` 扫到 1234 个算子，重新生成 `tools/ops_scanner/ops_list.md`，内容与 Git 一致。 | [系统安装日志](../glm47-zero3-smoke/torch-musa-native-rebuild/scan-deps-install.log) · [扫描结果](../glm47-zero3-smoke/torch-musa-native-rebuild/scan-ops.log) |
| 沿用的系统训练栈 | `torch==2.9.0.post1`、`transformers==5.16.1`、`DeepSpeed==0.19.3+f2f11ddb`、`mate==0.2.8.post2`、`flash-attn-3==0.2.8.post2+musa`、`triton==3.2.0+musa4.3.10`、`accelerate==1.12.0`、`peft==0.18.0`。本次没有重装 torch。构建前记录的 torch `RECORD`、`libtorch_cpu.so`、`_C*.so`、`__init__.py` 四项 SHA-256 在整理本文时再次全部通过。 | [构建前哈希](../glm47-zero3-smoke/torch-musa-native-rebuild/torch-before.sha256) · [安装后校验](../glm47-zero3-smoke/torch-musa-native-rebuild/native-install-check.log) |

venv 的 `include-system-site-packages = true` 使训练进程能导入系统里的 torch、torch_musa 和 MATE。venv 自己的 site-packages 提供新版 datasets 和 TRL，editable 安装使 ms-swift 指向这棵训练工作树。以下是同机重建训练 venv 的命令。最后一步将工作树中的源码接入 venv。

```bash
cd ${WORKSPACE_ROOT}/ms-swift
venv_dir=${WORKSPACE_ROOT}/.venvs/ms-swift
${PYTHON} -m venv --system-site-packages "$venv_dir"
"$venv_dir/bin/python" -m pip install --no-deps \
    datasets==4.8.4 trl==0.29.1 librosa==0.11.0 audioread==3.1.0 pooch==1.9.0
"$venv_dir/bin/python" -m pip install --no-deps --no-build-isolation --config-settings editable_mode=compat -e .
```

## 3. FusedAdamW 移植

### 3.1 参考哪份代码，最终编译哪份代码

| 角色 | 版本与文件 | 对应内容 |
|---|---|---|
| 参考实现 | `${WORKSPACE_ROOT}/torch_musa`，提交 `ea6d1acc3da569f4853555ec674384ef3dfe7130`。[FusedAdam.muh](../torch_musa/torch_musa/csrc/aten/ops/musa/optimizer/FusedAdam.muh) | 在 `FusedAdamMathFunctor::run` 搜索 `fast_ilp = 8`，可见 FP32 四张量分支。每次按 8 个 float 处理，AdamW 通过 `apply_param_decay` 将解耦衰减作用于参数。 |
| 移植起点 | `${TORCH_MUSA_ROOT}`，提交 `38f68e99f587e8d820fe516f580d84e4f27c397a` 加用户已有的本地修改。[移植前 FusedAdam.mu](../glm47-zero3-smoke/fused-adamw-decay-port/FusedAdam.mu.before) | 已有 FP32 无衰减的对齐向量分支、梯度只读加载、参数与动量的向量读写。首次单独编译测的就是这个版本。 |
| 实际编译 | [目标 FusedAdam.mu](${TORCH_MUSA_ROOT}/torch_musa/csrc/extension/FusedAdam.mu)，函数同为 `FusedAdamMathFunctor::run`。[本次增量 diff](../glm47-zero3-smoke/fused-adamw-decay-port/port.diff) | 将参考实现里的 8 元素向量宽度与参数衰减公式接到目标树已有的 extension 内核。最终 wheel 从这棵树生成。 |

判定“这次改了什么”的依据是 `FusedAdam.mu.before → port.diff → FusedAdam.mu`。源文件 SHA-256 从 `da2ca6d0d0880da3d8c99088e6831e6168d0b8581328708aaddc4eb50d00f554` 变为 `78537b75f59d603febc7a7abd4eb02f2e5045d89d946b2e07ce55f23ba3906bc`。在临时副本上把这份 diff 应用到备份，得到的文件与实际构建源码逐字节一致。同树的 `common/multi_tensor_apply.muh` 在首次单编和最终整包构建时哈希相同。`CMakeLists.txt`、`build.sh` 和 `docker/common/install_mkl.sh` 也有早于本次移植的工作树改动。复现构建应使用当时的工作树，单独检出提交会缺少这些本地内容。[首次单编源码哈希](../glm47-zero3-smoke/fused-adam-rebuild/sources.sha256) · [整包构建源码哈希](../glm47-zero3-smoke/torch-musa-native-rebuild/sources.sha256)

### 3.2 热路径具体改动

GLM 的模型以 BF16 训练，ZeRO-3 调用 AdamW 时更新 **FP32 主参数分片**。按本机单个 rank 的实际形状，有四个非零衰减的大组，每组约 7.01 亿至 10.32 亿个元素，`weight_decay=0.1`。还有一个 31,840 元素的零衰减组。移植前，已有 FP32 快速分支要求 `!has_weight_decay`，四个大组都会落到通用更新路径。[逐组形状和时间](../glm47-zero3-smoke/fused-adamw-decay-port/bench.json)

1. **扩大快速分支的匹配条件。** 在 `FusedAdamMathFunctor::run` 中把最后一项从 `!has_weight_decay` 改为 `(!has_weight_decay || adam_mode == ADAM_MODE::ADAMW)`。这条分支要求 FP32、`depth == 4`（参数、梯度、一阶矩、二阶矩）、关闭 AMSGrad、无梯度缩放、标量学习率且 `maximize=false`。运行时还检查 `all_aligned`。目标树用原有 ILP 检查参数长度、chunk 长度和四个指针的对齐，条件不满足时走通用路径。
2. **按衰减选择向量宽度。** 新增 `constexpr int vector_width = has_weight_decay ? 8 : ilp`。非零衰减的 AdamW 每线程每轮处理 8 个 FP32 元素，零衰减的 FP32 分支沿用 16 个。把向量类型、每个 chunk 的向量数、元素偏移、梯度的 `float4` 加载次数，以及两个展开循环的上限全部改用 `vector_width`。8 元素路径用两次 `float4` 只读加载取梯度，参数和两份矩继续使用目标实现已有的 `robust_load` 和 `robust_store`。
3. **在同一内核内写回解耦衰减。** 向量循环前以 FP32 算出 `decay = 1 - lr * weight_decay`。内核按原有顺序用梯度更新一阶矩和二阶矩，计算含偏差校正与 `eps` 的 Adam 更新量，暂存于局部 `grad_vec`。有衰减时写回 `param = decay * param - update`，零衰减时写回 `param -= update`。这样权重衰减只参与参数更新。参考头文件还处理了标量尾部及其他优化器模式，本次移植改动的范围可逐行对照补丁。[移植前实现](../glm47-zero3-smoke/fused-adamw-decay-port/FusedAdam.mu.before) · [完整改动](../glm47-zero3-smoke/fused-adamw-decay-port/port.diff)

### 3.3 训练时怎么调用

ms-swift 选择 `musa_fused_adamw` 后创建 `torch_musa.optim.FusedAdamW`。其 `step()` 选取标量学习率入口，`_fused_adamw_impl` 按设备和 dtype 分组，调用 `ext_module.fused_adamw(...)`。系统 `torch_musa._ext` 中的 pybind 绑定进入 `FusedAdamWKernel`，由 `multi_tensor_apply_for_fused_adam_weight_decay_dispatch` 根据该参数组的 `weight_decay != 0` 选择模板实例。最终 8 个 rank 均实际加载了系统 site-packages 下的 `torch_musa/lib/lib_ext_musa_kernels.so`。[Python 调用](${TORCH_MUSA_ROOT}/torch_musa/optim/fused_adamw.py) · [扩展绑定](${TORCH_MUSA_ROOT}/torch_musa/csrc/extension/C_frontend.cpp) · [8 个 rank 的加载记录](../glm47-zero3-smoke/torch-musa-native-rebuild/rank-kernel-paths.json)

## 4. 从单独编译到系统安装

**单独编译验证。** 实验先用 `mcc` 为 `mp_31` 编译目标 `FusedAdam.mu`，用 `g++` 链接测试绑定生成 `fused_adam_local.so`。两次编译分别保留为 `fused-adam-rebuild/`（移植前）和 `fused-adamw-decay-port/`（移植后），用于在同一 Python 环境中切换内核做数值、速度对照。日常训练加载的是随后安装的系统 wheel。[单编脚本](../glm47-zero3-smoke/fused-adamw-decay-port/build.sh) · [测试绑定](../glm47-zero3-smoke/fused-adamw-decay-port/binding.cpp)

**准备构建用的 PyTorch 源码。** 首次将 `PYTORCH_REPO_PATH` 指向 `${PYTORCH_ROOT}` 时，torch_musa 的算子代码生成在解析 `musa_functions.yaml:506` 时报错。实际处理是复制一份 PyTorch 源码到 `glm47-zero3-smoke/torch-musa-native-rebuild/pytorch-build-src`，将 `PYTORCH_REPO_PATH` 指向这份副本并执行一次 `bash build.sh -p`。这个步骤只给源码副本应用仓库补丁。补丁后的 `aten/src/ATen/native/native_functions.yaml` 与已安装 torchgen 中的文件 SHA-256 一致。[首次构建错误](../glm47-zero3-smoke/torch-musa-native-rebuild/build.log) · [应用补丁日志](../glm47-zero3-smoke/torch-musa-native-rebuild/source-patch.log) · [两份 schema 哈希](../glm47-zero3-smoke/torch-musa-native-rebuild/operator-schema.sha256)

**整包构建与安装。** 下列命令对应本机已打补丁的源码副本和已装好构建依赖的系统 Python。本机 MUSA SDK 位于 `${MUSA_HOME}`，指向 `musa-4.3.10`。仓库的 `-m` 选择仅构建 torch_musa，`-w` 生成 wheel。构建脚本会刷新 `dist/` 并尝试安装生成的包。旧、新 wheel 的包版本号均为 `2.9.0.post1`，因此最后用系统解释器按明确的 wheel 路径强制重装。[仓库构建说明](${TORCH_MUSA_ROOT}/README.md) · [整包构建日志](../glm47-zero3-smoke/torch-musa-native-rebuild/build-native.log) · [安装日志](../glm47-zero3-smoke/torch-musa-native-rebuild/install.log)

```bash
cd ${TORCH_MUSA_ROOT}
export MUSA_HOME=${MUSA_HOME}
export PYTORCH_REPO_PATH=${WORKSPACE_ROOT}/glm47-zero3-smoke/torch-musa-native-rebuild/pytorch-build-src
export TORCH_MUSA_ARCH_LIST=31 MAX_JOBS=88 PIP_NO_INDEX=1 PIP_NO_DEPS=1
bash build.sh -m -w
${PYTHON} -m pip install --force-reinstall --no-deps ./dist/torch_musa-2.9.0.post1-cp312-cp312-linux_x86_64.whl
```

当时 wheel 已生成，末尾的 `scripts/scan_ops.sh` 因缺少 `openpyxl` 退出。给系统 Python 补上 `openpyxl==3.1.5`、`et-xmlfile==2.0.0` 后，单独重跑 `bash scripts/scan_ops.sh`，得到 1234 个算子，生成的算子清单与 Git 中一致。[扫描依赖安装日志](../glm47-zero3-smoke/torch-musa-native-rebuild/scan-deps-install.log) · [扫描结果](../glm47-zero3-smoke/torch-musa-native-rebuild/scan-ops.log)

**安装指纹。** wheel 元数据版本为 `2.9.0.post1`，运行时 `torch_musa.__version__` 为 `2.9.0.post1+38f68e9`。同版本部署用下面的 SHA-256 区分产物。本文复核了 wheel 和已安装内核库的哈希。构建前记录的系统 torch `RECORD`、`libtorch_cpu.so`、Python 扩展 `_C` 和 `torch/__init__.py` 在安装后全部校验通过。旧扩展留有哈希，现有记录没有留存可直接回装的旧 wheel。[产物校验记录](../glm47-zero3-smoke/torch-musa-native-rebuild/native-install-check.log) · [旧扩展哈希](../glm47-zero3-smoke/torch-musa-native-rebuild/extension-before.sha256)

| 文件 | SHA-256 |
|---|---|
| [本机安装的 wheel](${TORCH_MUSA_ROOT}/dist/torch_musa-2.9.0.post1-cp312-cp312-linux_x86_64.whl) | `8623973eb4ba69d90648e5de1557335e1252a6f9aa70456e21bf98c50423835c` |
| [系统内核库](${TORCH_MUSA_SITE}/lib/lib_ext_musa_kernels.so) | `4fa6d7c8e3cb09cb20ed1a2b49c0bc74c36dbe950c3bc153ddf901caca90490f` |

### 验证结果

| 测试 | 实际比较与结果 |
|---|---|
| 数值对照 | 对长度 1、63、1024、16385、31840 的张量运行 8 次更新，分别验证 Adam 和 AdamW 的衰减 0 与 0.1。AdamW 在 `weight_decay=0.1` 时，移植后相对移植前的最大参数绝对差为 `5.96e-8`，一阶矩、二阶矩和步数完全一致。无衰减时这四项最大差均为 0。[测试脚本](../glm47-zero3-smoke/fused-adamw-decay-port/verify.py) · [原始结果](../glm47-zero3-smoke/fused-adamw-decay-port/correctness.json) |
| 单独编译，五组 ZeRO-3 FP32 主参数 | 同一张 S5000 上，各组同步测量 `optimizer.step()`，取各组中位数后相加。用户原先的本地 fused 版本 **580.04 ms**，移植后 **81.98 ms**，同轮普通 PyTorch AdamW **410.38 ms**。其中 1,001,996,288 元素的非零衰减组从 155.45 降到 21.83 ms，31,840 元素的零衰减组两版均约 0.41 ms。[五组原始计时](../glm47-zero3-smoke/fused-adamw-decay-port/bench.json) |
| 系统 wheel 复测 | 通过仓库的 FusedAdam / FusedAdamW 测试 14 项。同样五组的中位数之和为 **80.64 ms**，同轮普通 PyTorch AdamW 为 **409.37 ms**。测试脚本检查加载的 Python 扩展和底层库路径。[仓库测试结果](../glm47-zero3-smoke/torch-musa-native-rebuild/pytest-native.log) · [单测脚本](../glm47-zero3-smoke/torch-musa-native-rebuild/native_bench.py) · [完整数据](../glm47-zero3-smoke/torch-musa-native-rebuild/native-bench.json) |
| 当时的 8 卡训练对照 | 单编验证阶段，第 3–10 步平均耗时，普通 AdamW 为 **7.180 秒/步**，移植版为 **6.918 秒/步**，降幅 **3.64%**。十步逐步 loss 最大绝对差为 0.003701。该对照使用当时的训练配置，最终组合的计时见第 7 节。[同轮端到端结果](../glm47-zero3-smoke/fused-adamw-decay-port/training-comparison.json) |

## 5. 数据、缓存与仓库外实验

### 生成固定训练集

训练集由 `${WORKSPACE_ROOT}/glm47-zero3-smoke/generate_random_8202.py` 生成。脚本读取 `${MODEL_DIR}` 的 tokenizer，从排好序的英文词元池用种子 `42` 抽样，构造 40 条用户与助手对话。每条对话都用训练模式的 `glm4_7` 模板重新编码，校正助手回复长度，并检查 `input_ids` 和 `labels` 都恰好有 8202 个位置。[生成代码](../glm47-zero3-smoke/generate_random_8202.py)

在本机执行以下命令即可重建训练集并计算校验值。

```bash
cd ${WORKSPACE_ROOT}
.venvs/ms-swift/bin/python glm47-zero3-smoke/generate_random_8202.py
sha256sum glm47-zero3-smoke/random-8202-seed42.jsonl
```

生成器将 JSONL 写在脚本所在目录。训练入口默认读取该文件，40 行，SHA-256 为 `bbc7d8ff07174d871562b27a1192446e170b312308aa2d08a834d9b5c22ac539`。[训练集](../glm47-zero3-smoke/random-8202-seed42.jsonl) · [原始生成日志](../glm47-zero3-smoke/generate_random.log)

200 步长测的独立验证集由 `native-convergence-ZJyskT/generate_heldout.py` 使用种子 `20261202` 生成，共 64 条，SHA-256 为 `c2b2c841a47c5a11d11475d5f23ad5456e7188d257a217ec4a25a81f2a962b7f`。[验证集生成代码](../glm47-zero3-smoke/native-convergence-ZJyskT/generate_heldout.py) · [验证集](../glm47-zero3-smoke/native-convergence-ZJyskT/heldout-8202-seed20261202.jsonl)

### 缓存与实验产物

- **按要求删除的产物。** 11 月 30 日清理了临时 LoRA 的 `checkpoint-1`、8 卡全参单步测试的 13 分片 `checkpoint-1`、对应的 `last-checkpoint` 链接、临时 LoRA 的 `ms-cache` 以及 ModelScope 中来源匹配测试 JSONL 的预处理缓存，当时释放约 55.85 GiB。首轮 8202-token 五步测试后也清理了该数据的预处理缓存。训练日志仍在，后续运行可重新生成缓存。[LoRA 输出目录](${TMP_RUN_ROOT}/output/v1-20261130-173559) · [全参单步输出目录](../glm47-zero3-smoke/output/v0-20261130-174140) · [五步输出](../glm47-zero3-smoke/random-8202-output/v1-20261130-180202)
- **编译与工具缓存。** torch_musa 的首轮失败构建目录 `build-first-attempt` 和临时扫描依赖目录 `scan-deps` 已删除，成功构建的源码副本、wheel、实验用独立扩展和日志保留。测试还使用过 `${TMP_ADAMW_BENCHMARK}`、`${TMP_LINT_DIR}` 等临时文件。运行产生或复用 Triton、MATE、Torch extensions、pre-commit 和 ModelScope 的共享缓存，以及仓库中的 `__pycache__`、`.pytest_cache`。这些共享目录没有逐文件的实验前快照，无法可靠归属其中每个文件。
- **VeOmni 对照环境。** 大写 [VeOmni](../VeOmni)（`dad0a00f`）用作算子参考，小写 [veomni](../veomni)（`6804f68b`）用作训练对照。适配改在实验目录的源码副本。兼容性探测用局部 `deps/` 加载 `transformers==5.2.0`、`tokenizers==0.22.2`、`jsonargparse==4.53.0`，`veomni_musa_moe_token_permute.so` 在实验副本中编译。这些局部依赖仅供该对照使用。[局部依赖](../glm47-zero3-smoke/veomni-lower-yNhCxs/deps) · [扩展构建记录](../glm47-zero3-smoke/veomni-optimized-3Nulad/build-permute.log) · [实验配置](../glm47-zero3-smoke/veomni-optimized-3Nulad/measure.sh)

下表中的路径均相对于 [glm47-zero3-smoke](../glm47-zero3-smoke)。该目录同时保存实验源码、配置、日志、指标、路由张量和 profiler 产物。日常启动只依赖其中的固定训练 JSONL。12-03 的并行策略复测另见[汇总记录](../glm47-zero3-smoke/parallel-strategies-mls113/README.md)。

| 用途 | 目录或文件 |
|---|---|
| 最初全参、保存和长样本验证 | `train.jsonl`、`train-long.jsonl`、`output/`、`long/`、`random-8202-output/`，以及顶层生成、运行、注册和退出检查日志 |
| RMSNorm、AdamW、MoE、路由、计算顺序 | `musa-rmsnorm-adamw/`、`musa-rmsnorm-only/`、`kernel-microbench/`、`rms-attribution/`、`moe-dispatch/`、`mate-routing/`、`order-aligned/`、`router-rope/`、`top4-combine/`、`dispatch-backward/` |
| Adam 独立扩展、移植、整包重编 | `fused-adam-rebuild/`、`fused-adamw-decay-port/`、`torch-musa-native-rebuild/` |
| 归档复现、注意力、确定性、通信重叠、投影直接写输出 | `archive-comparison/`（包含用户归档的展开副本）、`attention-framework-default-xsZSa4/`、`full-mate-default/`、`direct-output-default-4Cysr4/` |
| BS4、OOM、分块损失与 MFU | `bs4-direct-default-bIOp6A/`、`bs4-integrated-iGAMY5/`、`bs4-mfu-fcdU8G/`、`head-chunk-comparison-LszvCC/`、`chunk-rows-aligned-xUS0uC/` |
| 小写 veomni 基础适配、优化、与 ms-swift 的成对替换 | `veomni-lower-yNhCxs/`、`veomni-optimized-3Nulad/`、`veomni-swift-attribution-9ymIYW/` |
| 共享专家 SwiGLU、原生算子消融、长期收敛、最终接入 | `shared-swiglu-EWMDON/`、`torch-musa-native-ab-Tn3HBR/`、`native-convergence-ZJyskT/`、`native-default-S2cWoS/` |

## 6. 最终采用组合的验证记录

| 记录 | 结果 |
|---|---|
| 原生组合的 10 步配对测试 | 旧配置 10.560 秒/步，原生 RMSNorm、RoPE、两处 SwiGLU 加自写 top-4 为 9.516 秒/步。相同权重和输入下，46 个 MoE 层中有 10.72% 的 token×层换了至少一个专家。更新 10 次后，原生组合相对旧配置的变化为 9.03%，旧配置自身独立复跑为 9.25%。第 10 步训练 loss 分别为原生 10.95513、旧配置 10.95522。[同轮汇总](../glm47-zero3-smoke/torch-musa-native-ab-Tn3HBR/summary.json) · [路由记录](../glm47-zero3-smoke/torch-musa-native-ab-Tn3HBR/routes.json) |
| 200 步训练与独立验证集 | 同一数据顺序，两次旧配置、一次原生组合。第 6–200 步，旧配置 A/B 为 10.456 / 10.447 秒/步，候选为 **9.377 秒/步、22.65% 有效 MFU，113.24 TFLOP/s/卡，8 卡合计 905.96 TFLOP/s**。末步训练 loss 依次为 0.005762 / 0.008764 / 0.005094。第 200 步验证 loss 依次为 **18.77048 / 18.86002 / 18.91088**。候选与 B 差 0.05087，小于 A/B 之间的 0.08954，与 A 差 0.14041。实验预设的基线中点判据有两项验证指标未通过，原始结果保留该判定。用户查看复跑差距后明确采用最快组合。[实验协议](../glm47-zero3-smoke/native-convergence-ZJyskT/protocol.json) · [逐项结果](../glm47-zero3-smoke/native-convergence-ZJyskT/results.json) |
| 长测专用改动 | 初次基线在第 25 步验证后恢复训练时 OOM。实验插件在评估后调用 `empty_partition_cache()` 释放 ZeRO-3 保留的参数，三轮正式长测共用这项处理。该插件还记录数据顺序、逐 rank 计时、算子和路由。日常训练脚本不加载此插件。[实验插件](../glm47-zero3-smoke/native-convergence-ZJyskT/observe.py) · [中断日志](../glm47-zero3-smoke/native-convergence-ZJyskT/interrupted-control-a/control-a.log) |
| 采用后在主工作树复测 | 8 卡、BS4、8202 token 跑完 10 步，末步训练 loss **10.95564461**，第 6–10 步 **9.329 秒/步、22.77% 有效 MFU，113.84 TFLOP/s/卡，8 卡合计 910.69 TFLOP/s**，关闭权重保存。8 个 rank 均命中预期原生算子。MFU 使用每样本 265.483 TFLOPs、约定的单卡 BF16 参考峰值 500 TFLOP/s，计时取各 rank 最慢的更新步。[训练日志](../glm47-zero3-smoke/native-default-S2cWoS/training/v0-20261202-203706/logging.jsonl) · [调用与计时](../glm47-zero3-smoke/native-default-S2cWoS/observed) · [按 500 TFLOP/s 复算](../glm47-zero3-smoke/glm47-mfu-500.csv) |

最后一次采用原生组合有独立的 [7 个文件前后哈希](../glm47-zero3-smoke/native-convergence-ZJyskT/adoption-files.json) 和 [增量补丁](../glm47-zero3-smoke/native-convergence-ZJyskT/verified-native.patch)。该补丁以当时已经完成 MoE、AdamW、BS4 和分块 CE 优化的工作树为起点。训练仓库的接入入口为本地 ms-swift 工作树（基线 `e7119a6b954115eadeb0a975d745395aa912097c`）和第 1 节启动脚本。

## 7. MFU 复算与最初基线

[MFU 脚本](scripts/benchmark/glm47_mfu.py) 从 GLM 配置计算每条样本的前反向 FLOPs。本项目按每卡 BF16 参考峰值 500 TFLOP/s 报告 MFU。每种 FLOPs 口径同时给出单卡平均和整机合计 TFLOP/s，分别对应脚本输出的 `tflops_per_gpu` 和 `total_tflops`。MFU（%）为每样本训练 FLOPs × 全局 batch × 100 ÷（平均更新秒数 × 卡数 × 500 × 10¹²）。本实验的 SFT 有效口径计精确因果三角、路由投影与 4101 行词表投影。Megatron 口径计 8202 行词表投影、近似因果三角和 MLA 投影的两个归一化项。两者均按每 token 的 4 个路由专家和 1 个共享专家计数，MTP 关闭。

在本仓库根目录可直接复算。第一条命令读取早期 rank 0 日志中累计均值的两个窗口端点，第二条取本轮每一步最慢 rank，再对窗口求均值。

```bash
python scripts/benchmark/glm47_mfu.py --global-batch 8 --steps 2 5 \
    --swift-log ../glm47-zero3-smoke/random-8202-output/v1-20261130-180202/logging.jsonl
python scripts/benchmark/glm47_mfu.py --global-batch 32 --steps 6 10 \
    --rank-timers ../glm47-zero3-smoke/parallel-strategies-mls113/swift-zero3-control-metrics
```

初版取第一轮成功完成固定 8202-token 随机数据训练的 8 卡运行，使用 rank 0 训练日志。20 步 BS1 对照、BS4 复跑和 200 步长测取每一步最慢 rank，再对窗口求均值。表内各组都使用梯度累积 1。算力单位为 TFLOP/s。

| 运行与窗口 | 全局 batch | 秒/步 | SFT 有效 MFU | SFT 单卡／8 卡合计 | Megatron MFU | Megatron 单卡／8 卡合计 |
|---|---:|---:|---:|---:|---:|---:|
| 初版 BS1，第 1–5 步 | 8 | 25.569906 | 2.08% | 10.38／83.06 | 2.14% | 10.68／85.41 |
| 初版 BS1，第 2–5 步 | 8 | 23.803270 | 2.23% | 11.15／89.23 | 2.29% | 11.47／91.75 |
| 初版 BS1 对照，第 6–20 步 | 8 | 23.263973 | 2.28% | 11.41／91.29 | 2.35% | 11.73／93.87 |
| 当前 BS1 对照，第 6–20 步 | 8 | 4.061957 | 13.07% | 65.36／522.87 | 13.44% | 67.20／537.64 |
| 当前 BS4 复跑，第 6–10 步 | 32 | 9.331849 | 22.76% | 113.80／910.37 | 23.40% | 117.01／936.09 |
| 当前 BS4 长测，第 6–200 步 | 32 | 9.377321 | 22.65% | 113.24／905.96 | 23.29% | 116.44／931.55 |

[初版实参](../glm47-zero3-smoke/random-8202-output/v1-20261130-180202/args.json) · [初版日志](../glm47-zero3-smoke/random-8202-output/v1-20261130-180202/logging.jsonl) · [当前启动脚本](train_glm47_flash_zero3.sh) · [当前实参](../glm47-zero3-smoke/parallel-strategies-mls113/swift-zero3-control/v0-20261203-154740/args.json) · [当前 8 卡计时](../glm47-zero3-smoke/parallel-strategies-mls113/swift-zero3-control-metrics)

[BS1 同批量对照](../glm47-zero3-smoke/loss-bs1-20-57Wkg3/comparison.json) · [分布策略对照](../glm47-zero3-smoke/parallel-strategies-mls113/README.md) · [历史 MFU 的 500 TFLOP/s 复算明细](../glm47-zero3-smoke/glm47-mfu-500.csv)。明细逐行列出实验名、原始计时路径、窗口、全局 batch 和两种 FLOPs 口径的结果。早期实验快照中按 460 TFLOP/s 发布的百分比可乘 0.92 换算。
