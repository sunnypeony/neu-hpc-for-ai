# 项目规则

## 目标
用 CUDA Tile C++ 实现 Qwen3 的批量推理引擎（HPC 课程作业），从零开始搭建。
参考实现：HF transformers 的 modeling_qwen3.py。
本作业只要求正确性，不要求性能；性能优化留到以后的作业。

## 仓库与目录范围
- 本仓库包含多个课程作业。本作业的所有内容都在 `week7_qwen3_4B_cuTile/` 文件夹中
- 只在 `week7_qwen3_4B_cuTile/` 内新增或修改文件，不得改动其他作业的文件夹和仓库根目录的文件
- 所有命令（生成测试、编译、Modal 运行）都以 `week7_qwen3_4B_cuTile/` 为工作目录
- Modal 脚本只挂载 `week7_qwen3_4B_cuTile/` 文件夹，不挂载整个仓库

## CUDA Tile C++ 参考资料（重要）
- CUDA Tile C++ 是 CUDA 13.3 才加入的新 API，你的训练数据里很可能没有准确的知识
- 写任何 CUDA Tile 代码前，先阅读 `docs/cutile/` 中的官方文档和课程示例
- API 用法以 `docs/cutile/` 和本项目中已经编译通过的 .cu 文件为准
- 不确定某个 API 是否存在或怎么用时，不要猜：先查文档；查不到就在交接报告中列出问题
- 编译失败时，把完整报错写进交接报告，不要为了编译通过而改用非 CUDA Tile 的写法

## 工具链
- 编译和运行都在 Modal 的 GPU 上进行（本地没有 GPU）
- Modal 镜像、CUDA 版本、GPU 型号、编译命令以阶段 2 第一步（vector add 冒烟测试）验证通过的配置为准，记录在本节下方
- 阶段 2 冒烟测试（`smoke_test/`，2026-10-18）验证通过的配置：
  - Modal 镜像：`modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")`，
    pip 安装 `torch==2.14.1`（自带 CUDA 13.0 运行时）、`safetensors==0.8.0`、`sqlalchemy>=2.0`、`numpy`
  - CUDA 版本：13.4（镜像 13.4.3，nvcc V13.4.92）；驱动 610.57.04
  - GPU：Modal `gpu="A10"`（实际分到过 NVIDIA A10G 和 NVIDIA A10，都是 sm_86，都能运行）
  - 编译命令（冒烟测试为 `smoke_test/vector_add.cu`）：
    `nvcc --enable-tile -std=c++20 -arch=sm_80 -shared -Xcompiler -fPIC -Ikernels modules/qwen3_<module>.cu -o build/libqwen3_<module>.so`
  - `.so` 通过 ctypes 调用；`extern "C"` 包装函数返回 `cudaError_t`（0 表示成功）
  - 镜像中 `sqlite3.sqlite_version` 为 3.44.2（≥ 3.37）
- 可执行程序（阶段 9 起：`engine/qwen3_generate.cu`、`engine/qwen3_tokenize.cpp`）的编译命令（`modal_jobs/modal_common.compile_program`）：
  `nvcc --enable-tile -std=c++20 -arch=sm_80 -Ikernels engine/<x> -o build/<x 去掉扩展名> -I/opt/tokenizers-cpp/include -I/opt/nlohmann
  -L/opt/tokenizers-cpp/rust/target/release -ltokenizers_c -ldl -lpthread -lm`
- C++ tokenizer 和 JSON 库在 Modal 镜像构建时按固定版本获取（`modal_jobs/modal_common.py`），不提交进仓库：
  - mlc-ai/tokenizers-cpp，commit `c586c52f93f7b060753bd2388eb96a105cb7374d`，克隆到 `/opt/tokenizers-cpp`；
    用 rustup 安装的 Rust 1.97.0 在 `rust/` 中 `cargo generate-lockfile`、`cargo update -p tokenizers --precise 0.21.4`、
    `cargo build --release`，得到静态库 `libtokenizers_c.a`；程序通过 `engine/tokenizer.h` 使用其 C API（`include/tokenizers_c.h`）
  - nlohmann/json v3.11.3 的单头文件 `json.hpp`（GitHub release），放在 `/opt/nlohmann/nlohmann/json.hpp`
  - 可执行程序运行时不依赖 Python（静态链接 tokenizer 库）
- benchmark（阶段 10 起）只有 `modal_jobs/modal_benchmark.py` 使用 Modal `gpu="A100-80GB"`（sm_80，与 `-arch=sm_80` 一致）；
  其他模块测试和端到端测试仍用 `modal_common.GPU`（A10）
- 在云端会话（经 HTTPS 代理）里使用 modal 客户端需要 `pip install 'modal[api-proxy-support]'`

## 工作流（每个模块都按这个流程）
1. `tests/generate_<module>_test.py`：随机权重跑 HF 模块，按 schema 写入 SQLite（`build/<module>_test.db`）
2. `modules/qwen3_<module>.cu`：CUDA Tile C++ 实现，编译成共享库（`build/libqwen3_<module>.so`）
3. `tests/run_<module>.py`：调用共享库，和数据库中的期望输出比对
4. `modal_jobs/modal_<module>.py`：在 Modal GPU 上编译并运行测试
- 目录（阶段 11 起）：新模块的各文件分别放在：可复用的 kernel 和调用序列放 `kernels/<module>.cuh`，`extern "C"` 包装放
  `modules/qwen3_<module>.cu`，生成器和 runner 放 `tests/`（`generate_<module>_test.py`、`run_<module>.py`，生成器共用的
  输入构造也放 `tests/`），Modal 脚本放 `modal_jobs/modal_<module>.py`；schema 和 SQLAlchemy 模型在 `schema/`，
  推理服务在 `server/`，C++ tokenizer 和自包含程序在 `engine/`，benchmark 在 `benchmark/`；编译产物（`.so`、可执行文件）
  和生成的 `.db` 都放 `build/`（`.gitignore` 忽略，不提交）
- 运行方式（阶段 11 起）：所有命令以 `week7_qwen3_4B_cuTile/` 为工作目录；运行命令前先 `mkdir -p build`
  （`build/` 被 `.gitignore` 忽略，全新 checkout 后不存在，生成器无法创建 `build/<module>_test.db`；
  远程由 `modal_common.compile_module` / `compile_program` 在编译前创建）；Python 脚本一律用 `python -m <目录>.<文件名>`
  运行（如 `python -m tests.run_mlp build/mlp_test.db build/libqwen3_mlp.so`、`modal run -m modal_jobs.modal_mlp`），
  跨目录 import 以作业根目录为起点（如 `from schema import db`、`from tests.runner import run_tests`），不修改 `sys.path`；
  `.cu` 中用 `#include "<x>.cuh"` 引用 kernel 头文件，nvcc 用 `-Ikernels` 指定目录；Modal 远程的工作目录是上传后的
  `week7_qwen3_4B_cuTile/`（`modal_common.WORKDIR`），远程的编译产物也放在其中的 `build/`
- schema 和 SQLAlchemy 模型由阶段 1 产出，所有模块共用，不为单个模块另建表
- Qwen3MLP 是第一个实现的模块；之后的模块以 MLP 的四个文件为结构模板，尽量复用代码
- 共用文件（阶段 3 起）：
  - `tests/run_<module>.py` 只包含 TOL（及推导注释）、ctypes 声明和 `run_case()`，最后调用 `runner.run_tests`
    并用 `sys.exit` 传出结果（一个文件可以依次测多个 class_name，如 attention 的两级测试）；
    读库、比对（含形状检查、按 class_name 选择的 pad 行策略）、逐 case 输出和汇总都在 `tests/runner.py` 中
  - `modal_jobs/modal_<module>.py` 只定义 app 并调用 `modal_common.compile_and_run("<module>")`，远程函数返回测试的退出码，
    本地入口 `raise SystemExit(...)`，所以本地 `modal run` 的退出码就是测试结果；
    镜像、GPU、timeout、nvcc 命令都在 `modal_jobs/modal_common.py` 中
  - kernel 共用（阶段 5 起）：tile 代码不能跨编译单元调用，可复用的 kernel 放在 `kernels/` 的头文件中，由各 `modules/qwen3_<module>.cu`
    `#include`：`kernels/common.cuh`（include、`bf16`、`finish_launches()`）、`kernels/linear.cuh`、`kernels/rmsnorm.cuh`、`kernels/rope.cuh`；
    阶段 6 起还有 `kernels/attention.cuh`（融合 attention kernel 和 Qwen3Attention 的调用序列）、`kernels/mlp.cuh`（`gate_up_silu_kernel` 和 Qwen3MLP 的调用序列）；
    阶段 7 起还有 `kernels/decoder_layer.cuh`（残差加法 `add_kernel` 和 Qwen3DecoderLayer 的调用序列 `launch_qwen3_decoder_layer`，由 `modules/qwen3_decoder_layer.cu` 和 `modules/qwen3_model.cu` 共用）
  - ctypes 共用（阶段 8 起）：`server/model_lib.py`（`modules/qwen3_model.cu` 的 ctypes 声明 `load()`、按 state_dict 名字组装权重指针并
    分配中间缓冲区的 `forward()`），由 `tests/run_model.py` 和 `server/server.py` 共用；误差度量 `runner.worst_ratio` 由 `runner.run_tests`
    和 `server/test_server.py` 共用
  - 推理服务（阶段 8 起）：`server/server.py`、`server/test_server.py`、`modal_jobs/modal_server.py`；`modal_jobs/modal_common.py` 另有 `compile_module()`、
    `run_script()` 和缓存 checkpoint 的 Modal Volume（`week7-hf-cache`，挂载为 `HF_HOME`）
  - 自包含 C++ 程序（阶段 9 起）：`kernels/model.cuh`（`embedding_kernel` 和 Qwen3ForCausalLM 的调用序列 `launch_qwen3_model`，
    由 `modules/qwen3_model.cu` 和 `engine/qwen3_generate.cu` 共用；`modules/qwen3_model.cu` 只保留 `extern "C"` 包装）、`engine/tokenizer.h`（tokenizer
    的加载、encode、decode，由 `engine/qwen3_generate.cu` 和 `engine/qwen3_tokenize.cpp` 共用）、`engine/qwen3_generate.cu`、`engine/qwen3_tokenize.cpp`、
    `engine/test_generate.py`、`modal_jobs/modal_generate.py`；`server/test_inputs.py`（测试 prompt、`MAX_NEW_TOKENS`、HF 参考模型）由 `server/test_server.py`
    和 `engine/test_generate.py` 共用；`modal_jobs/modal_common.py` 另有 `compile_program()`
  - benchmark（阶段 10 起）：`benchmark/benchmark.py`、`benchmark/benchmark_results.md`、`modal_jobs/modal_benchmark.py`
  - 生成器共用（阶段 6 起）：`tests/attention_inputs.py`（padding 的 case 列表、2D/4D mask、position_ids）；阶段 7 起还有 `tests/layer_init.py`（decoder layer 的权重初始化 `PROJ_SCALE`、`init_decoder_layer`）
- TOL 推导（阶段 6 起每个模块必做）：在 CPU 重放中，用与测试相同的输入和权重，另算一个
  不做任何中间舍入的 fp32 参考。对每个 class_name 报告三个最坏比值：重放 vs HF、HF vs fp32、
  重放 vs fp32，并写明最坏比值出现在哪个 case、哪个位置。TOL 依据“重放 vs HF”的最坏比值确定。
  如果“重放 vs fp32”超过“HF vs fp32”的 2 倍，先查明原因，再定 TOL。
  三个比值写进交接报告和 PROGRESS.md。分析脚本不提交。

## 硬性要求
- 所有模型计算在 CUDA Tile kernel 中完成，不得调用 torch/cuBLAS 做模型计算
- attention 必须是单个融合 kernel（flash attention，online softmax）
- 所有模块支持 batch（batch 维度 + padding mask）
- 单模块测试用随机权重；端到端测试先用 Qwen/Qwen3-0.6B 真实权重，最后用 Qwen/Qwen3-4B
- 生成参考数据时 HF 使用 attn_implementation="eager"

## 推理与文本生成
- 不实现 KV cache（KV cache 是性能优化，本作业不需要）
- 必须实现自回归文本生成：输入文本 prompt，逐个生成 token，最后解码成文本
- 生成方式：每生成一个 token，都把完整序列（prompt + 已生成的 token）重新跑一遍完整 forward，
  取最后一个位置的 logits，用 greedy（argmax）选出下一个 token，拼到序列末尾；
  直到遇到 eos 或达到 max_new_tokens
- 没有 KV cache 就不存在 prefill / decode 两个阶段之分，每一步都是同一个完整 forward
- `qwen3_generate`（`engine/qwen3_generate.cu`）是自包含的 C++ 推理程序，`server/server.py` 是 Python 推理服务，两者的生成流程相同
- batch 中各序列长度不同时使用左 padding + attention mask；某条序列生成 eos 后，
  后续步骤用 pad 填充，不再计入结果
- 与 HF 对比两项：单次 forward 的 logits（本实现 vs HF fp32 的误差不超过 HF bf16 vs fp32
  的 2 倍），以及 HF generate(do_sample=False, use_cache=False) 的生成结果（token ids 和文本）

## 代码风格
- 简短、直白、可读；一行一个赋值；不加多余的防御性检查
- 这是用我们自己生成的数据的受控流程，信任数据格式，不做冗余校验
- 不加调试、来源追踪、实验追踪等额外基础设施，也不为假想的未来需求做抽象

## Git
- 本作业的主分支是 `week7_qwen3_4B_cuTile`（不是仓库默认分支）
- 每个阶段从最新的 `week7_qwen3_4B_cuTile` 拉出新分支，命名 `week7-stage-<N>-<name>`
  （例如 `week7-stage-2-mlp`）
- PR 的目标分支（base）必须是 `week7_qwen3_4B_cuTile`，不得指向仓库默认分支
- 不得直接推送到 `week7_qwen3_4B_cuTile` 或仓库默认分支
- 不提交大文件：模型权重、生成的 .db 数据库、编译产物（.so）都加入 .gitignore（`week7_qwen3_4B_cuTile/.gitignore`；
  .db 和编译产物放在 `build/`）

## 进度记录
- 每个阶段结束时更新 `week7_qwen3_4B_cuTile/PROGRESS.md`：
  阶段状态（未开始 / 进行中 / 已提 PR / 已 merge）和重要决定

## 交接报告
每个阶段结束时，由你（Claude Code）按以下格式填写并输出交接报告。
所有字段都要填；某项不适用就写"无"。

```markdown
## 交接报告：阶段 N - <名称>
- 分支 / PR：（分支名、PR 链接、PR 的 base 分支）
- 新增/修改的文件：（每个文件一句话说明）
- 运行方式：（具体命令）
- 测试结果：通过 X / 共 Y；最大绝对误差；使用的容差
- 测试覆盖：batch size、序列长度、dtype 等覆盖了哪些情况
- 与指令的偏差：（没按指令做的地方及原因）
- 不确定的地方 / 需要人工判断的问题：
- 已知局限：
```
