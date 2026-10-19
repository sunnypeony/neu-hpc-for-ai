# 进度

基线分支：`week7_qwen3_4B_cuTile`。所有代码在 `week7_qwen3_4B_cuTile/` 下。
状态取值：未开始 / 进行中 / 已提 PR / 已 merge。

| 阶段 | 分支 | 内容 | PR | 状态 |
|---|---|---|---|---|
| 0 | week7-stage-0-setup | CUDA Tile 参考资料（docs/cutile/）、项目骨架、环境检查 | [#5](https://github.com/sunnypeony/neu-hpc-for-ai/pull/5) | 已 merge |
| 1 | week7-stage-1-schema | `db.py`：SQLite schema + SQLAlchemy 模型，所有模块共用 | [#7](https://github.com/sunnypeony/neu-hpc-for-ai/pull/7) | 已 merge |
| 2 | week7-stage-2-mlp | 第一步：Modal 上的 vector add 冒烟测试，确定工具链并写进 CLAUDE.md，并确认本地和 Modal 镜像中 `sqlite3.sqlite_version` ≥ 3.37（schema 使用了 STRICT）；然后实现 Qwen3MLP 四件套，作为后续模块的模板 | [#8](https://github.com/sunnypeony/neu-hpc-for-ai/pull/8) | 已 merge |
| 3 | week7-stage-3-rmsnorm | Qwen3RMSNorm（含 q_norm / k_norm） | [#9](https://github.com/sunnypeony/neu-hpc-for-ai/pull/9) | 已 merge |
| 4 | week7-stage-4-rope | Rotary embedding（Qwen3RotaryEmbedding + apply_rotary_pos_emb） | [#10](https://github.com/sunnypeony/neu-hpc-for-ai/pull/10) | 已 merge |
| 5 | week7-stage-5-attention | Qwen3Attention：单个融合 flash attention kernel（GQA、causal + padding mask、online softmax），两级测试（任务明细见下） | [#11](https://github.com/sunnypeony/neu-hpc-for-ai/pull/11) | 已 merge |
| 6 | week7-stage-6-decoder-layer | Qwen3DecoderLayer（含残差连接） | [#12](https://github.com/sunnypeony/neu-hpc-for-ai/pull/12) | 已 merge |
| 7 | week7-stage-7-model | Qwen3ForCausalLM（Qwen3Model + lm_head）的批量前向（embedding、逐层 decoder layer、最后的 norm、lm_head），只用随机权重测试，输出 logits 与 HF 比对，测试存数据库 | [#13](https://github.com/sunnypeony/neu-hpc-for-ai/pull/13) | 已 merge |
| 8 | week7-stage-8-generate | 推理服务（Python tokenizer）：真实权重（先 Qwen3-0.6B，后 Qwen3-4B）的单次 forward logits 与 HF 对比（在自回归生成之前完成）；然后是 batch、自回归 greedy 生成、与 HF generate 对比（任务明细见下） | [#14](https://github.com/sunnypeony/neu-hpc-for-ai/pull/14) | 已 merge |
| 9 | week7-stage-9-tokenizer | C++ tokenizer 与自包含的生成程序：选用现成的 C++ tokenizer 库，用 HF tokenizer 校验 token ids；新增运行时不依赖 Python 的 C++ 生成程序 `qwen3_generate`，`server.py` 保持不变（任务明细见下） | [#15](https://github.com/sunnypeony/neu-hpc-for-ai/pull/15) | 已 merge |
| 10 | week7-stage-10-benchmark | 性能测试：在不同 batch size 和序列长度下，对比本实现与 HF 的性能（任务明细见下） | [#16](https://github.com/sunnypeony/neu-hpc-for-ai/pull/16) | 已 merge |
| 11 | week7-stage-11-restructure | 目录重构：文件按角色移入子目录（schema/、kernels/、modules/、tests/、modal_jobs/、server/、engine/、benchmark/，编译产物和数据库在 build/），只改路径引用，不改计算逻辑、文件名和测试内容；重新生成所有测试库并在 Modal 上重跑全部回归测试 | [#17](https://github.com/sunnypeony/neu-hpc-for-ai/pull/17) | 已 merge |
| 12 | week7-stage-12-report | README 工作流指南和最终报告（原计划的阶段 11，顺延；任务明细见下） | | 未开始 |

（阶段 3 之后的拆分是建议，可按需调整。）

### 阶段 5、8–10、12 任务明细
阶段 5 `week7-stage-5-attention`（两级测试）：
1. flash attention kernel 单独测试：对照 HF 的 `eager_attention_forward`，覆盖 GQA、causal mask、padding mask 和不同 batch / 序列长度
2. 整个 Qwen3Attention 模块测试：q/k/v 投影、q_norm/k_norm、RoPE、attention、o_proj，复用阶段 2–4 的 kernel，对照 HF 的 Qwen3Attention

阶段 8 `week7-stage-8-generate`：
1. 加载真实权重和 tokenizer（Python 库）：先用 Qwen3-0.6B，最后用 Qwen3-4B。第一项任务（在自回归生成之前）：对单次 forward 比较 logits（运行时与 HF 直接对比，不存数据库），通过后再做生成
2. batch 推理：左 padding + attention mask；某条序列生成 eos 后，后续步骤用 pad 填充，不计入结果
3. 自回归 greedy 生成：不用 KV cache，每生成一个 token 都把完整序列重新跑一遍 forward，取最后位置的 logits 做 argmax，拼到序列末尾，直到 eos 或 max_new_tokens
4. 与 HF 对比：单次 forward 的 logits（本实现 vs HF fp32 不超过 HF bf16 vs fp32 的 2 倍），以及 `generate(do_sample=False, use_cache=False)` 的 token ids 和文本

阶段 9 `week7-stage-9-tokenizer`：
1. 选用现成的 C++ tokenizer 库并接入，不自己实现 tokenizer
2. 用一组文本对比该库与 HF tokenizer 的 token ids（encode 和 decode 都要对比）
3. 新增运行时不依赖 Python 的 C++ 生成程序 `qwen3_generate`（读取 checkpoint 目录、C++ tokenizer、C++ 读取 safetensors、生成流程与 `server.generate` 相同），与 HF generate 对比；`server.py` 保持不变

阶段 10 `week7-stage-10-benchmark`（按阶段 10 的指令执行，替代原计划中的 `use_cache=True` 对比、显存和图表）：
1. Qwen/Qwen3-4B，bf16，Modal A100-80GB；HF 默认加载（不指定 attn_implementation）
2. 单次 forward 延迟：随机 token ids，无 padding，batch ∈ {1, 4, 16} × seq_len ∈ {128, 512, 2048}；本实现 `Server.forward`，HF `model(input_ids)`
3. 生成耗时：随机 prompt，长度 128，batch ∈ {1, 4, 16}，固定 32 个新 token，两边禁用 eos；本实现 `Server.generate_ids`，HF `generate(use_cache=False)`；报告总耗时和 tokens/s
4. 每个配置预热 1 次、测 3 次取中位数，计时前后设备同步；结果表写入 `benchmark_results.md`

阶段 12 `week7-stage-12-report`（原计划的阶段 11，因阶段 11 改为目录重构而顺延）：
1. 编写 `week7_qwen3_4B_cuTile/README.md` 工作流指南：环境与 Modal 配置、生成测试数据、编译、运行单模块测试、端到端生成、benchmark 的具体命令
2. 编写最终报告：整体架构、各 kernel 的设计（尤其是融合 flash attention）、正确性结果（各模块误差、生成结果与 HF 是否一致）、阶段 10 的性能结果与分析、已知局限

## 阶段 0 产出
- `docs/cutile/`：CUDA Tile 参考资料
  - `CHEATSHEET.md`：常用写法速查，每条注明出处
  - `official/`：官方文档全文（API Reference 25 页、Programming Guide 的 tile 章节、nvcc 的 tile 编译页面）
  - `nvidia-samples/`：NVIDIA 官方示例
  - `examples/`：课程示例
  - `API_REFERENCE.md`：头文件 API 索引
- 项目骨架：`.gitignore`、`requirements.txt`、`PROGRESS.md`
- 环境检查（云端容器，2026-10-17）：
  - Python 3.13.16；sqlalchemy 2.1.4 和 modal 1.6.2 由 pip 安装
  - torch、transformers、safetensors 未安装（PyPI 上可安装）
  - modal 未认证；`gh` 的 token 无效（GitHub 操作改用 MCP 工具）
  - 没有 GPU，也没有 nvcc

## 阶段 1 产出
- `schema.sql`：schema 的唯一来源。三张 STRICT 表：`module`（类名 + safetensors 权重）、`module_arg`（构造参数，一行一个标量）、`test_case`（safetensors 输入 / 期望输出）
- `db.py`：与 `schema.sql` 一致的 SQLAlchemy 模型；`connect(path)` 执行 `schema.sql` 建库，每个连接开启 `PRAGMA foreign_keys = ON`
- `check_db.py`：极简检查，在临时数据库里写入再读出一个 module、几条 module_arg 和一个 test_case，并确认不存在的 `module_id` 会被拒绝

## 重要决定
- 阶段 0：CUDA Tile API 依据为 `docs/cutile/`，可信度从高到低：课程示例 > 官方文档全文 `official/` > NVIDIA 官方示例 > `cuda_tile.h` 13.4.92。见 `docs/cutile/CHEATSHEET.md`
- 阶段 0：工具链建议使用 CUDA 13.4（多项 API 是 13.4 才加入的）
- 阶段 0：课程实测可用的工具链是 A10 + CUDA 13.4.59 + 驱动 580 + `nvcc --enable-tile -std=c++20 -arch=sm_80`；阶段 2 冒烟测试时在 Modal 上确认
- 阶段 0：从官方文档中确认、影响后续实现的规则（详见 CHEATSHEET 第 12 节）：
  - grid 不能超过 `ceil(n/tile)`：完全越界的块即使用 masked 访问也是 UB
  - half/bf16 tile 与 float 标量混合运算是 ill-formed，要先转成 float
  - `sum`/`reduce_max` 在元素类型中计算，归约前先转成 float
  - kernel 参数只能是指针和标量，不能按值传 struct
  - 权重切片指针要保持 16 字节对齐
- 阶段 0：不实现 KV cache；文本生成采用每步重算完整序列的方式（每步都是同一个完整 forward，没有 prefill/decode 之分），详见 CLAUDE.md“推理与文本生成”
- 阶段 0：不自己实现 tokenizer，使用现成的 C++ tokenizer 库；选型、接入以及与 HF tokenizer 的对比是阶段 8 的明确任务
- 阶段 1：`schema.sql` 是 schema 的唯一来源；`db.py` 不再内嵌 SQL，`connect()` 读取并执行 `schema.sql`，SQLAlchemy 模型与之保持一致。表使用 STRICT，要求 SQLite ≥ 3.37
- 阶段 1：每个新连接执行 `PRAGMA foreign_keys = ON`（通过 SQLAlchemy 的 connect 事件），引用不存在的 `module_id` 会被拒绝
- 阶段 1：数据库只存随机权重的测试；真实权重的测试在运行时直接和 HF 对比，不存数据库
- 阶段 1：schema 只存重建计算和判定结果所需的数据：类名、权重、构造参数、输入、期望输出。dtype 和形状从张量本身读取；容差、设备、`attn_implementation="eager"`、比较哪些输出，都是 runner 的固定策略，不进数据库
- 阶段 1：`module_arg` 存下模块计算用到的所有标量参数，包括取自默认值的，这样 CUDA 端不依赖 HF 的默认值。Qwen3Config 字段和 `__init__` 参数（如 `eps`、`layer_idx`）在同一命名空间；出现在 `__init__` 签名里的名字直接传给构造函数，其余的传给 Qwen3Config
- 阶段 1：`use_cache` 等设置是 Qwen3Config 字段，存进 `module_arg`；Qwen3DecoderLayer 和 Qwen3Model 的测试用例一律 `use_cache=False`。没有 `test_case_arg` 表
- 阶段 1：transformers 5.x 的 Qwen3Config 严格检查类型（bool 字段不接受 0/1），所以 `module_arg` 有单独的 `bool_value` 列；`rope_theta` 作为标量 kwarg 传入，由 Qwen3Config 合并进 `rope_parameters`
- 阶段 1：`inputs` 只存 forward 的张量参数，键为参数名，tuple 元素写成 `name.0`、`name.1`；缺失的参数不传，使用默认值。`outputs` 中 tuple 用 `0`、`1`（单个张量的输出存为 `0`），ModelOutput 用字段名；None 不存
- 阶段 1：生成器约定（阶段 2 起所有生成器遵守）：
  - 列表/字典类型的配置（如 `layer_types`、`rope_parameters`）不存；改存它们依赖的、计算会用到的标量：`use_sliding_window=False`、`rope_theta`。`max_window_layers` 不存（仅在滑动窗口开启时有意义）
  - CUDA 实现的固定前提：所有层都是全局 attention，RoPE 为标准类型（无 `rope_scaling`）
  - 计算用到的其他标量都要存，例如 `attention_bias=False`、`hidden_act='silu'`、`rms_norm_eps`、`head_dim`
  - Qwen3Attention 的输出只存键 `0`（attn_output），不存 attn_weights；runner 只比对 `0`
  - 阶段 5 的 `eager_attention_forward` 存成一行 module：权重为空 bundle，`num_key_value_groups` 和 `scaling` 存入 `module_arg`，`dropout` 固定为 0，作为 runner 策略
- 阶段 1：`requirements.txt` 固定 `torch==2.14.1`、`transformers==5.20.1`、`safetensors==0.8.0`（阶段 1 验证时使用的版本）
- 阶段 2：工具链为 Modal `nvidia/cuda:13.4.3-devel-ubuntu24.04` + A10（A10G）+ `nvcc --enable-tile -std=c++20 -arch=sm_80 -shared -Xcompiler -fPIC`，详见 CLAUDE.md“工具链”
- 阶段 2：权重和激活使用 bf16；矩阵乘用 fp32 累加；kernel 之间的中间结果（如 MLP 的 h）存为 bf16，与 HF bf16 模块的舍入位置一致
- 阶段 2：中间缓冲区由 Python 端用 torch 分配后传给 `extern "C"` 函数；`extern "C"` 函数返回 `cudaError_t`
- 阶段 2：容差为 runner 策略：`|actual - expected| <= TOL * (|expected| + mean|expected|)`，MLP 用 TOL = 2^-5（理由见 `run_mlp.py` 注释和阶段 2 交接报告）
- 阶段 2：运行方式为 `python run_<module>.py <db> <lib.so>`；数据库文件名 `<module>_test.db`，不提交
- 阶段 3 起所有模块遵守的约定（由阶段 2 确定）：
  1. 精度约定：kernel 内部用 fp32 计算，kernel 之间传递的张量用 bf16；不刻意模仿 HF 的中间舍入
  2. 容差规则：所有模块的单元测试沿用 `|actual − expected| ≤ TOL · (|expected| + mean|expected|)` 的形式。TOL 按模块分别确定：先在 CPU 上按 kernel 的数值方式重放全部 case，得到最坏比值，再取留有余量的 2 的幂作为 TOL。报告中写明最坏比值和所取的 TOL。端到端测试的判定标准到阶段 8 另定
- 阶段 3：读库、比对、逐 case 输出和汇总抽到 `runner.py` 的 `run_tests(db_path, class_name, run_case, tol)`；每个 `run_<module>.py` 只写 TOL、ctypes 声明和 `run_case()`
- 阶段 3：Modal 镜像、GPU、nvcc 命令和“编译 + 运行”步骤抽到 `modal_common.py`；每个 `modal_<module>.py` 只定义 app 和 `compile_and_run("<module>")`
- 阶段 3：RMSNorm 接口按“行数 × 行长”设计：`qwen3_rmsnorm(x, weight, out, rows, hidden, eps)`，任何最后一维为 hidden 的连续张量都视为 (rows, hidden)，阶段 5 的 q_norm / k_norm 直接复用；eps 由 runner 从 `module_arg` 读取后作为 kernel 参数传入
- 阶段 3：RMSNorm 的 TOL = 2^-6（CPU 重放最坏比值 2^-7.11 = 7.24e-3）
- 阶段 4：`runner.py` 先比较形状，actual 与 expected 形状不同即判为 FAIL（防止广播导致误判通过）；max_abs_err 用 `torch.maximum` 累计，NaN 会显示出来
- 阶段 4：`run_<module>.py` / `modal_<module>.py` 的内容约定写入 CLAUDE.md“工作流”
- 阶段 4：`smoke_test/` 在开发期间保留，阶段 10 最终提交前删除；删除时要同时修改 `modal_common.py` 的 docstring 和 CLAUDE.md“工具链”中引用它的地方
- 阶段 4：RoPE 测试对象为 `Qwen3RotaryEmbedding` + `apply_rotary_pos_emb` 的组合：输入 q (batch, heads, seq, head_dim)、k (batch, kv_heads, seq, head_dim)、position_ids (batch, seq) int64，输出 `0` = 旋转后的 q、`1` = 旋转后的 k。module 记为 `Qwen3RotaryEmbedding`，weights 为空 bundle（inv_freq 是 non-persistent buffer），`module_arg` 存 `head_dim`、`rope_theta`。只支持默认 RoPE 类型
- 阶段 4：RoPE 接口 `qwen3_rope(x, positions, out, tokens, heads, head_dim, theta)`，一次处理一个张量（q、k 各调用一次）；kernel 布局为连续的 (batch, seq, heads, head_dim)，即 view + q_norm/k_norm 之后、transpose 之前的布局，阶段 5 可直接接 RMSNorm 的输出。runner 负责 HF 布局与 kernel 布局之间的转换
- 阶段 4：RoPE 的 TOL = 2^-5（CPU 重放最坏比值 2^-6.24 = 1.33e-2，GPU 实测相同）
- 阶段 4（补记）：RoPE 没有持久化状态（`inv_freq` 是 `persistent=False` 的 buffer，不在 `state_dict()` 中），所以 RoPE 的 weight bundle 为空，属设计如此
- 实现上的固定前提（所有模块）：所有层都是全局 attention，不实现 sliding window（`use_sliding_window=False`）；`attention_bias=False`（投影没有 bias）；只支持默认 RoPE（`rope_type='default'`，无 `rope_scaling`）
- README 的通用工作流指南推迟到阶段 10 再写
- 阶段 5：测试库中同一 case 的输入/输出键顺序每次不同，原因在读取端：库里 safetensors 头部的顺序是确定的，但 `safetensors.torch.load` 返回的 dict 按哈希顺序排列，每个进程不同。`runner.load_sorted()` 读取后按名字排序（输入、输出、权重都用它），比对逻辑不变
- 阶段 5：`runner.run_tests` 改为返回是否全部通过（不再自己 `sys.exit`），`run_<module>.py` 用 `sys.exit` 传出；`compile_and_run` 返回 runner 的退出码，`modal_<module>.py` 的本地入口 `raise SystemExit(run.remote())`，远程函数 `timeout=3600`（`modal_common.TIMEOUT`）。故意调小 TOL 验证过本地退出码为 1
- 阶段 5：`modal_common.py` 的 `add_local_dir` 忽略列表加入 `.venv` 和 `__debug__`；不改用 `.gitignore`，因为它排除了必须上传的 `.db`
- 阶段 5：可复用的 kernel 抽成头文件（`common.cuh`、`linear.cuh`、`rmsnorm.cuh`、`rope.cuh`），`qwen3_mlp.cu`、`qwen3_rmsnorm.cu`、`qwen3_rope.cu`、`qwen3_attention.cu` 通过 `#include` 复用；常量加模块前缀（`LINEAR_BM`、`RMSNORM_BR`、`ROPE_BH` 等）避免同一编译单元内重名
- 阶段 5：attention 两级测试在同一个 `attention_test.db` 和 `qwen3_attention.cu` 中：`eager_attention_forward`（只测融合 kernel，输入键为 HF 参数名 `query`、`key`、`value`，以及 2D `attention_mask`）和 `Qwen3Attention`（输入 `hidden_states`、`position_ids`、2D `attention_mask`；`position_embeddings` 和 4D mask 由生成器在调用 HF 前构造，不存）。期望输出只存 `0`（attn_output）
- 阶段 5：只支持左 padding。生成器传给 HF 的 4D additive mask 由 2D `attention_mask` 和 causal 规则构造：允许的位置为 0，其余为 bf16 的最小值（与 `transformers.masking_utils.eager_mask` 相同）
- 阶段 5：pad 行比较策略（runner 实现，不改库里存的 HF 输出）：case 有 2D `attention_mask` 时，期望输出中 pad query 行一律视为 0，即要求 kernel 在这些行输出 0。左 padding 时 pad query 没有任何有效 key，HF 在这些行的输出没有意义；要求输出 0 而不是“不比较”，是因为下游模块中 0×NaN 仍是 NaN，pad 行一旦是 NaN 或 Inf 就会污染有效位置
- 阶段 5：有 padding 的 case，`position_ids` 按 HF generate 处理左 padding 的方式构造：`attention_mask.long().cumsum(-1) - 1`，再把 pad 位置填 0（transformers 5.20.1 `generation/utils.py` 的 `GenerationMixin._prepare_position_ids_for_generation`）
- 阶段 5：融合 attention kernel 的输入/输出布局为 (batch, seq_len, heads, head_dim)，即投影输出直接 view 的布局；输出正好是 HF attn_output 的布局，可直接接 o_proj，完整模块中没有任何 transpose。第一级测试由 runner 把 HF 布局 (batch, heads, seq_len, head_dim) 转过来
- 阶段 5：attention 的 TOL：`eager_attention_forward` 取 2^-3，`Qwen3Attention` 取 2^-2。CPU 重放最坏比值：第一级 2^-3.58（8.34e-2），对不做中间舍入的 fp32 参考，HF 为 2^-3.46、重放为 2^-8.10，误差来自 HF 把分数和 softmax 概率舍入成 bf16；第二级 2^-3.08（1.19e-1，余量只有约 1.05 倍），HF 与重放对 fp32 参考的偏差相当（2^-3.56 和 2^-3.03），来源是两边都把 q、k 在 kernel 之间舍入成 bf16（投影、norm、RoPE 之后，舍入位置不同），再被尖锐的 softmax 放大。决定：第二级 TOL 改为 2^-2（余量约 2.1 倍）；改后错误实现的最小比值仍约为 8×TOL，第一级维持 2^-3
- 阶段 6：TOL 推导新约定（用户决定，写入 CLAUDE.md“工作流”）：阶段 6 起每个模块在 CPU 重放中另算一个不做任何中间舍入的 fp32 参考，对每个 class_name 报告三个最坏比值（重放 vs HF、HF vs fp32、重放 vs fp32）及其所在 case 和位置；TOL 依据“重放 vs HF”确定；“重放 vs fp32”超过“HF vs fp32”的 2 倍时先查明原因。三个比值写进交接报告和 PROGRESS.md，分析脚本不提交
- 阶段 6：融合 attention kernel 和 Qwen3Attention 的调用序列移入 `attention.cuh`（`launch_attention`、`launch_qwen3_attention`），`gate_up_silu_kernel` 和 Qwen3MLP 的调用序列移入 `mlp.cuh`（`launch_qwen3_mlp`）；`qwen3_attention.cu`、`qwen3_mlp.cu` 只保留 `extern "C"` 包装。生成器共用的 `MASKS`、`PAD_SCALE`、`padding_mask`、`additive_mask`、`scale_pad`、`position_ids_for` 移入 `attention_inputs.py`（重构前后生成的 `attention_test.db` 三张表逐行相同）
- 阶段 6：残差加法用单独的 tile kernel `add_kernel`（在 `qwen3_decoder_layer.cu` 中），不融合进 `linear_kernel`：不改动 MLP 和 attention 共用的 `linear.cuh`；舍入位置与 HF 完全相同（o_proj / down_proj 的输出先舍入成 bf16，两数之和再舍入一次）；多一次读写对本作业（只要求正确性）无影响
- 阶段 6：pad 行策略按 class_name 选择（`runner.py`）：attention 的两个 class 沿用阶段 5 的规则（期望输出的 pad 行视为 0）；`Qwen3DecoderLayer` 不比较 pad 行的数值（经过残差和 MLP 后不再是 0，HF 在这些行的值也没有意义），但要求整个输出（含 pad 行）都是有限值，因为下一层 attention 中被屏蔽 key 的 p 是 0，而 0×NaN 仍是 NaN。只比较有效行时，`mean|expected|` 也只在有效行上计算
- 阶段 6：Qwen3DecoderLayer 的测试中，投影权重（q/k/v/o_proj、gate/up/down_proj）在默认初始化上乘 `PROJ_SCALE = 2.5`。默认初始化下 attention 输出与残差的 RMS 之比为 0.07–0.38、MLP 为约 0.10，子层的错误会被残差淹没；乘 2.5 后各 case 为 attention 0.42–2.39、MLP 0.67–1.76
- 阶段 6：Qwen3DecoderLayer 的 TOL = 2^-3。CPU 重放三个最坏比值：重放 vs HF 2^-4.41（4.71e-2，Qwen3-4B 2×300 case，batch 1 位置 51 第 1979 列）；HF vs fp32 2^-4.68（3.91e-2，同一 case，batch 0 位置 9 第 2078 列）；重放 vs fp32 2^-5.07（2.98e-2，Qwen3-4B 2×37 case，batch 1 位置 23 第 823 列），不超过 HF vs fp32 的 2 倍。TOL 余量约 2.7 倍
- 阶段 7：阶段划分调整（用户决定）：阶段 7 只用随机权重测试 Qwen3ForCausalLM 的完整 forward；真实 Qwen3-0.6B 权重的 logits 对比移到阶段 8，作为阶段 8 的第一项任务，在自回归生成之前完成（先对单次 forward 比较 logits，再做生成）。理由：0.6B 的 bf16 权重约 1.2 GB，超过 SQLite 单个 blob 默认约 1 GB 的上限；schema 规定 case 引用“保存的随机权重”；教授文档把真实权重测试放在 Inference Server 一节，权重和 tokenizer 都用 Python 库加载
- 阶段 7：Qwen3DecoderLayer 的 `add_kernel` 和调用序列移入 `decoder_layer.cuh`（`launch_qwen3_decoder_layer`），`qwen3_decoder_layer.cu` 只保留 `extern "C"` 包装；生成器共用的层初始化（`PROJ_SCALE`、`projections`、`init_decoder_layer`）移入 `layer_init.py`（重构前后生成的 `decoder_layer_test.db` 三张表逐行相同）
- 阶段 7：`qwen3_model.cu` 的层循环写在 C++ 中；各层权重每类一个“设备指针的 host 数组”（11 个数组，ctypes 传 `c_void_p * num_layers`）；embedding 写入 `hidden_a`，各层在 `hidden_a` / `hidden_b` 间交替读写，decoder layer 的中间缓冲区各层复用，最后的 norm 输出写入 `normed`；`tie_word_embeddings=True` 时 Python 端把 embedding 的指针同时作为 lm_head 权重传入
- 阶段 7：embedding 查表 `embedding_kernel`：grid = (tokens, ceil(hidden / 256))，每个 block 以标量读 `ids[t]`（[E✓:add] 的标量全局内存读），再用块形状 (1, 256) 的 `partition_view` 以 `load_masked(id, db)` 取出第 id 行（partition view mapping 下块坐标 (id, db) 即第 id 行、第 db 个 256 列）。没有用 13.4 才加入且未验证过的 `gather_scatter_view`
- 阶段 7：测试库 `class_name='Qwen3ForCausalLM'`；输入 `input_ids`、`position_ids`、2D `attention_mask`（生成器直接把这三个传给 HF，`position_ids` 由 `attention_inputs.position_ids_for` 构造），pad 位置为随机 token id；期望输出只存 `logits`（bf16，与 HF 返回的相同）。权重按 HF state_dict 的名字存储，tie 时不存 `lm_head.weight`。`module_arg` 沿用阶段 6 的参数名（去掉只属于单个 Qwen3DecoderLayer 的 `layer_idx`），新增 `vocab_size`、`num_hidden_layers`、`tie_word_embeddings`
- 阶段 7：HF 构造 Qwen3ForCausalLM 时的初始化（std 0.02、norm 权重全 1）被覆盖：embed_tokens（即 tied lm_head）和最后的 norm 为 `randn`；每层投影先 `reset_parameters()`（PyTorch 默认初始化，即阶段 6 直接构造 Qwen3DecoderLayer 时的初始化），再调用 `layer_init.init_decoder_layer`（4 个 norm 为 randn、投影乘 `PROJ_SCALE`）；另外 v_proj、o_proj 再乘 `ATTN_SCALE = 1.2`。原因：残差逐层增大，只用阶段 6 的初始化时第 1、2 层 attention 输出与残差的 RMS 之比低到 0.21（长序列）；整体加大 `PROJ_SCALE` 反而更低（MLP 输出比 attention 增长更快：3.0 → 0.18，5.0 → 0.12）。q_proj、k_proj 不影响 attention 输出大小（后面有 q_norm、k_norm），所以只乘 v_proj、o_proj
- 阶段 7：pad 行策略：`Qwen3ForCausalLM` 与 `Qwen3DecoderLayer` 相同（不比较 pad 行数值，但整个输出必须有限）；pad 行出现非有限值而判 FAIL 时，该 case 的输出行末尾注明 `non-finite in pad rows`
- 阶段 7：Qwen3ForCausalLM 的 TOL = 2^-2。CPU 重放三个最坏比值：重放 vs HF 2^-3.10（1.16e-1，小配置 2×200 case，batch 0 位置 136 第 76 列）；HF vs fp32 2^-3.33（9.92e-2，同一 case，batch 1 位置 148 第 200 列）；重放 vs fp32 2^-3.82（7.08e-2，小配置 2×300 case，batch 1 位置 226 第 408 列），不超过 HF vs fp32 的 2 倍。2^-3 只有约 1.08 倍余量，按阶段 5 的先例取 2^-2（余量约 2.2 倍）
- 阶段 7：错误实现“position_ids 用 0..L-1（忽略左 padding）”测不出来，且不可能用数值容差测出：它只把每行有效 token 的位置整体平移一个常数（该行的 pad 数），而 RoPE 下 attention 分数只依赖 q、k 的位置差，pad key 又被屏蔽，所以与正确实现在数学上等价（fp64 重放中两者在有效行上最大相差 1.2e-4，|logit| 最大约 147），差别只来自舍入
- 阶段 7（补记）：position_ids 用 0..L-1 的写法在 RoPE 下与正确实现等价（只差舍入），因此不作为错误实现
- 阶段 8：阶段划分调整（用户决定）：C++ tokenizer 从阶段 8 移出，单独成为阶段 9，原阶段 9（benchmark）、10（report）顺延为 10、11。理由：教授文档要求用 Python 库加载 tokenizer，作业要求用 C++ tokenizer。阶段 8 先用 Python tokenizer 打通端到端推理；阶段 9 接入 C++ tokenizer，用 HF tokenizer 校验 token ids，然后让推理服务改用 C++ tokenizer
- 阶段 8：真实权重的 logits 判定方法（不做 CPU 重放推导 TOL）：同一组输入（input_ids、attention_mask、position_ids）跑本实现、HF bf16（eager）、HF fp32（eager），只比较有效行，用 `runner.worst_ratio`（`max |a − e| / (|e| + mean|e|)`，mean 只在有效行上算）求两个最坏比值：本实现 vs fp32、HF bf16 vs fp32；判定为前者不超过后者的 2 倍。误差度量抽成 `runner.worst_ratio`，`run_tests` 也改用它（判定不变）
- 阶段 8：生成对比时 HF 用 `generate(do_sample=False, use_cache=False)`：HF 也每步重算完整序列，与本实现的算法一致。HF 一侧用 bf16（eager），与本实现的权重 dtype 相同；判定为每条序列到第一个 eos（含）为止的 token ids 完全一致，eos 之后不比较
- 阶段 8：本实现的生成与 HF generate（transformers 5.20.1 `generation/utils.py`）保持一致：position_ids 由左 padding 的 attention_mask 按 `cumsum − 1`、pad 位置填 0 构造（894–916 行）；每步 attention_mask 末尾补 1（1277–1282 行），position_ids 末尾补“最后一个 + 1”（1265–1276 行）；已结束的序列下一个 token 换成 pad（3263–3264 行），pad 位置的 mask 仍补 1、仍参与后续 forward；全部序列结束或达到 max_new_tokens 时停止。eos 取 `generation_config.json` 的 `[151645, 151643]`，pad 取 151643（`<|endoftext|>`，同时也是 eos 之一）
- 阶段 8：`do_sample=False` 时 `generation_config.json` 中的 temperature 0.6、top_k 20、top_p 0.95 不会改变 logits：这些 warper 只在 `do_sample=True` 时加入（`_get_logits_processor`，1583–1610 行）；repetition_penalty 等其他处理器的设置都为 None。实测 logits processor 列表为空，`output_logits` 与 `output_scores` 逐位相同。因此两边都不需要另外关掉
- 阶段 8：checkpoint 固定 revision：Qwen/Qwen3-0.6B `c1899de289a04d12100db370d81485cdf75e47ca`，Qwen/Qwen3-4B `1cfa9a7208912126459214e8b04321603b3df60c`（`server.REVISIONS`）；`snapshot_download` 下载到 Modal Volume `week7-hf-cache`。计算参数从 `config.json` 读取（键名与 `module_arg` 相同，`model_lib.forward` 直接使用）
- 阶段 8：权重用 `safetensors.torch.load_file(..., device="cuda")` 按 state_dict 名字放到 GPU；`tie_word_embeddings=True` 时 lm_head 用 `model.embed_tokens.weight` 的指针。Qwen3-0.6B 的 `model.safetensors` 里另有一份 `lm_head.weight`（与 embed_tokens 逐位相同，HF 加载时同样被 tie 掉），不使用；Qwen3-4B 的 checkpoint 里没有 `lm_head.weight`
- 阶段 8：`qwen3_model.cu` 的 ctypes 声明和权重指针组装移入 `model_lib.py`，由 `run_model.py` 和 `server.py` 共用；`modal_common.py` 拆出 `compile_module()`、`run_script()`，镜像加装 `transformers==5.20.1`、设置 `HF_HOME`，加 Modal Volume。HF 模型在 CPU 上加载后 `.cuda()`（`device_map="cuda"` 需要另装 accelerate）
- 阶段 9：阶段计划调整（用户决定）：阶段 9 不再让 `server.py` 改用 C++ tokenizer，改为新增运行时不依赖 Python 的 C++ 生成程序 `qwen3_generate`，`server.py` 保持不变。理由：作业要求 tokenizer 用 C++，使程序 fully self-contained；教授文档要求用 Python 库搭建推理服务。两项要求分别由 C++ 程序和 `server.py` 满足
- 阶段 9：C++ tokenizer 选用 mlc-ai/tokenizers-cpp（Apache-2.0），固定在 commit `c586c52f93f7b060753bd2388eb96a105cb7374d`（2026-05-20），只用它的 C API（`tokenizers_c.h` + Rust 静态库 `libtokenizers_c.a`），不编译它的 C++ 包装层（那一层还要编译 sentencepiece、msgpack）。理由：它是 HF tokenizers Rust 库（crate 固定为 0.21.4，Apache-2.0）的 C 绑定，与 Python 端（tokenizers 0.23.3）是同一份实现，直接读取 checkpoint 的 tokenizer.json，不需要格式转换；NFC normalizer、Split 正则 pre-tokenizer（数字逐位）、byte-level BPE、added tokens、ByteLevel decoder 都由原实现处理；运行时不依赖 Python。不选的候选：meta-pytorch/tokenizers（纯 C++ 重写的 tokenizer.json 支持，依赖 abseil、re2、pcre2、sentencepiece 等子模块，normalizer / pre-tokenizer / decoder 是重新实现的，与 HF 逐位一致没有保证）；llama.cpp 的 tokenizer（要先转换成 GGUF，并带入整个 ggml）；google/sentencepiece（格式不同，不是 tokenizer.json 的 byte-level BPE）；tiktoken 的 C++ 移植（要转换词表格式，正则与 added tokens 需自行处理）
- 阶段 9：构建时依赖（只在 Modal 镜像构建时需要）：Rust 1.97.0（rustup）编译 tokenizer 静态库；nlohmann/json v3.11.3（MIT）单头文件约 900 KB，构建时下载，不提交进仓库，用于解析 config.json、generation_config.json、safetensors 头和测试输入
- 阶段 9：F 测试用单独的小程序 `qwen3_tokenize.cpp`（读取 JSON 列表，输出 C++ encode 的 ids 和对 HF ids 的 decode），因为 `qwen3_generate` 的命令行只接受 prompt，无法对给定 ids 做 decode
- 阶段 9：`qwen3_generate` 输出每条 prompt 一行 JSON：`prompt_ids`、`ids`（新 token，到第一个 eos（含）为止）、`text`（`ids` 去掉特殊 token 后的解码，与 `server.generate` 一致）。encode 用 `add_special_tokens=1`，与 HF `tokenizer(text)` 的默认值相同（Qwen3 不会加 token）
- 阶段 9：`qwen3_generate` 读取 checkpoint 目录中的所有 `*.safetensors`（与 `server.py` 相同；分片 checkpoint 的每个分片都是一个 `*.safetensors`，不需要读 index 文件）；scale 用 `pow((double)head_dim, -0.5)` 再转 float，与 `model_lib.forward` 经 ctypes 传入的值相同
- 阶段 9：Qwen3ForCausalLM 的 `embedding_kernel` 和调用序列移入 `model.cuh`（`launch_qwen3_model`），`qwen3_model.cu` 只保留 `extern "C"` 包装；测试 prompt 和 HF 参考模型移入 `test_inputs.py`
- 阶段 10：benchmark 只在 `modal_benchmark.py` 中使用 A100-80GB（sm_80），其他测试仍用 A10（CLAUDE.md“工具链”）
- 阶段 10：为了用随机 token ids 生成并禁用 eos，`Server.generate` 拆出 `generate_ids(input_ids, attention_mask, max_new_tokens, eos_token_ids)`（eos 列表为空时不提前停止）；`generate` 的行为不变（重跑 0.6B 的 D、E：比值 1.205、E 4 / 4）。HF 一侧把 `generation_config.eos_token_id` 设为 None，并用 `do_sample=False`（checkpoint 的 generation_config 默认 `do_sample=True`）
- 阶段 10：计时口径：本实现的 forward 计时包含 `Server.forward` 内的输入拷贝到 GPU 和中间缓冲区分配（生成时每一步都是如此）；HF 的 forward 输入预先放在 GPU 上，`model(input_ids)` 按默认设置（`use_cache=True`，会建 DynamicCache）。两边都计算所有位置的 logits
- 阶段 11：阶段计划调整（用户决定）：阶段 11 改为目录重构，原阶段 11（README 和最终报告）顺延为阶段 12
- 阶段 11：目录结构（文件名都不变，用 `git mv` 移动）：`schema/`（schema.sql、db.py、check_db.py）、`kernels/`（全部 .cuh，含 `model.cuh`）、`modules/`（qwen3_<module>.cu）、`tests/`（生成器、run_<module>.py、runner.py、attention_inputs.py、layer_init.py）、`modal_jobs/`（全部 modal_*.py，含 modal_benchmark.py）、`server/`（server.py、test_server.py，以及 model_lib.py 和 test_inputs.py）、`engine/`（qwen3_generate.cu、qwen3_tokenize.cpp、tokenizer.h、test_generate.py）、`benchmark/`（benchmark.py、benchmark_results.md）、`build/`（.so、可执行文件、.db；`week7_qwen3_4B_cuTile/.gitignore` 原有的 `build/`、`*.db`、`*.so` 规则已覆盖，未修改）。目标结构没有列出的文件：`model.cuh` 放 `kernels/`（所有 .cuh）；`model_lib.py`（qwen3_model.cu 的 ctypes 绑定，推理服务的一部分，`tests/run_model.py` 也用）和 `test_inputs.py`（端到端测试的 prompt 和 HF 参考模型）放 `server/`；`test_generate.py`（C++ 程序的端到端测试）放 `engine/`；`check_db.py`（schema 的检查）放 `schema/`；`requirements.txt` 留在作业根目录；`docs/`、`smoke_test/` 不动
- 阶段 11：Python 统一以作业根目录为 import 起点：脚本一律在 `week7_qwen3_4B_cuTile/` 下用 `python -m <目录>.<文件名>` 运行，跨目录 import 写成 `from schema import db`、`from tests.runner import run_tests`、`from server.server import Server`，不修改 `sys.path`（原 `modal_generate.py` 中的 `sys.path.insert` 已去掉）。每个 Python 目录加空的 `__init__.py`，使其成为普通包：命名空间包的优先级低于site-packages 中同名的普通包（如某些库附带的 `tests`），普通包按 sys.path 顺序取当前目录的那个
- 阶段 11：Modal 脚本用 `modal run -m modal_jobs.modal_<module>` 运行；`modal_common.py` 仍只上传 `week7_qwen3_4B_cuTile/`（到 `WORKDIR` = `/root/week7`），并用 `image.workdir(WORKDIR)` 把它设为远程函数的工作目录，远程进程的 `sys.path[0]` 即为 `WORKDIR`，所以远程 import 方式与本地相同（不再需要 `add_local_python_source("modal_common")`）。nvcc 加 `-Ikernels`，编译 `modules/qwen3_<module>.cu` / `engine/<x>`，产物写到 `WORKDIR/build/`（原来写 `/tmp/`）；数据库路径为 `WORKDIR/build/<module>_test.db`
- 阶段 11：在 CPU 上重新生成的 HF 期望输出在不同机器之间不保证逐位相同：输入和权重逐字节一致，但少数元素可能相差 1 个 bf16 ulp（推测与生成机器的 CPU 指令集导致的 matmul 实现不同有关，未验证）。因此重新生成数据库后，最大绝对误差的末位可能变化（阶段 8 的 `model_test.db` 也出现过 2.500 → 2.625）。回归比较应使用同一份数据库；判断是否通过以 TOL 为准
- 阶段 0：PR #4（把 CLAUDE.md 移到仓库根目录的方案）与“只在 `week7_qwen3_4B_cuTile/` 内工作”的约定冲突，已关闭，未合并

## 阶段 2 产出
- `smoke_test/`：工具链冒烟测试。`vector_add.cu`（bf16 vector add tile kernel，`extern "C"` 导出）、`run_vector_add.py`（ctypes 调用，与 CPU 结果逐位比对，检查 `sqlite3.sqlite_version` ≥ 3.37）、`modal_vector_add.py`。2026-10-18 在 Modal 上运行通过（用户账户上为 A10G，云端会话账户上为 A10；CUDA 13.4.3，驱动 610.57.04，sqlite 3.44.2），配置写入 CLAUDE.md“工具链”
- Qwen3MLP 四件套（后续模块的模板）：
  - `generate_mlp_test.py`：4 个 module（hidden×intermediate = 64×128、40×104、136×328、2560×9728）× 4 个输入形状（batch×seq = 1×1、1×7、2×5、3×33），bf16 随机权重，在本地 CPU 上运行 HF 生成期望输出
  - `qwen3_mlp.cu`：两个 tile kernel：`gate_up_silu_kernel`（gate、up 两个 fp32 累加器，SiLU 与乘法在 fp32 中完成，结果 h 存为 bf16）和通用的 `linear_kernel`（y = x Wᵀ，down_proj 使用，之后的投影层可直接复用）；tile 为 32×64，K 步长 64，边缘块用 masked load/store
  - `run_mlp.py`：用 SQLAlchemy 选出 `Qwen3MLP` 的测试用例，`run_case()` 是模块相关部分，其余（读库、比对、汇总）各模块通用
  - `modal_mlp.py`：挂载 `week7_qwen3_4B_cuTile/`（不含 docs、.so），编译 `qwen3_mlp.cu` 后运行 `run_mlp.py`
- 本地验证：`qwen3_mlp.cu` 用 CUDA 13.4.92 编译通过（无 GPU）；`run_mlp.py` 的读库和比对逻辑用 CPU 模拟的 kernel 数值验证过（16/16，最大绝对误差 3.9e-3）
- 2026-10-18 `modal run modal_mlp.py`（A10）：16 / 16 通过，最大绝对误差 3.906e-3（约 2 个 bf16 ulp），与 CPU 模拟一致

## 阶段 3 产出
- `runner.py`（新）：各模块共用的读库、比对、逐 case 输出和汇总；`run_mlp.py` 改为调用它（输出行中输入形状改为按参数名列出）
- `modal_common.py`（新）：共用的 Modal 镜像、GPU、nvcc 命令和 `compile_and_run()`；`modal_mlp.py` 改为调用它
- Qwen3RMSNorm 四件套：
  - `generate_rmsnorm_test.py`：4 个 module（hidden, eps）= (128, 1e-6)、(40, 1e-6)、(1000, 1e-5)、(2560, 1e-6)，权重为 `randn`（不是默认的全 1）；输入形状 batch×seq = 1×1、1×7、2×5、3×33，hidden=128 时输入为 4 维 (batch, seq, num_heads, 128)，num_heads 取 32 和 8；hidden=1000 和 2560 另有一个输入乘 1e-3 的 case（2×5），使 eps 影响结果。共 22 个 case
  - `qwen3_rmsnorm.cu`：`rmsnorm_kernel`，每个 block 处理 16 行，按 256 列的 tile 沿行循环两遍：第一遍 fp32 累加平方和，第二遍在 fp32 中计算 x · rstd · weight 后舍入一次成 bf16；尾部 tile 用 masked load/store
  - `run_rmsnorm.py`：TOL = 2^-6，`run_case()` 把输入视为 (rows, hidden)，eps 从 `module_arg` 读取
  - `modal_rmsnorm.py`
- CPU 重放：全部 22 个 case 的最坏比值 2^-7.11（7.24e-3）；把 eps 换成另一个值（1e-6 ↔ 1e-5）时，两个小输入 case 的比值为 0.54 和 1.26，远超 TOL，所以 eps 是否正确传入可以测出
- 2026-10-18 `modal run modal_rmsnorm.py`（A10）：22 / 22 通过，最大绝对误差 6.25e-2（|y| 在 8–16 区间时的 1 个 bf16 ulp）；重构后 `modal run modal_mlp.py`：16 / 16 通过，最大绝对误差 3.906e-3

## 阶段 4 产出
- 阶段 3 遗留项：`runner.py` 形状检查与 NaN 显示；CLAUDE.md 工作流补充共用文件约定；`smoke_test/` 的去留记录在“重要决定”。重跑 `modal run modal_mlp.py`：16 / 16；`modal run modal_rmsnorm.py`：22 / 22
- RoPE 四件套：
  - `generate_rope_test.py`：2 个 module（head_dim, rope_theta, q 头数, k 头数）= (128, 1e6, 32, 8)（Qwen3-4B）、(64, 1e4, 4, 2)；每个 module 4 个 case，position_ids 为 1×1 的 [[40000]]、1×7 的 arange、2×5 两行分别从 0 和 3 起、3×33 三行分别从 0、17、40927 起（最大 40959）。q、k 为 bf16 `randn`，共 8 个 case
  - `qwen3_rope.cu`：`rope_kernel`，grid = (tokens, ceil(heads / 8))，每个 block 处理一个 token 的 8 个头；把 x 视为 (tokens, heads, 2, head_dim/2)，第三维的块 0 / 1 分别取前半和后半，按 64 列的 tile 沿半维循环（尾部 masked）。inv_freq = 1 / `ct::pow`(theta, 2i/head_dim)（与 HF 的算式相同），角度 = p · inv_freq，`ct::cos` / `ct::sin`，旋转都在 fp32 中，最后舍入一次成 bf16
  - `run_rope.py`：TOL = 2^-5；q、k 各转置成 kernel 布局后调用一次，结果转回 HF 布局；head_dim、rope_theta 从 `module_arg` 读取
  - `modal_rope.py`
- CPU 重放：最坏比值 2^-6.24（case 4，3×33，最坏元素 1.325e-2 在起始位置 17 的那一行；起始 40927 的行为 1.320e-2，几乎相同；1×1 位置 40000 的 case 为 2^-6.60）。误差主要来自 HF 把 cos/sin 舍入成 bf16。把 rope_theta 换成另一个 module 的值（1e6 ↔ 1e4）时，各 case 的比值为 1.62–4.53，远超 TOL
- 2026-10-18 `modal run modal_rope.py`（A10）：8 / 8 通过，最大绝对误差 3.125e-2；GPU 输出与 CPU fp32 重放只有约 0.02% 的元素相差 1 个 bf16 ulp（集中在大位置的 case）

## 阶段 5 产出
- 阶段 4 遗留项：见“重要决定”中阶段 4（补记）与阶段 5 的前三条。重新生成三个测试库后在 Modal 上重跑：MLP 16 / 16、RMSNorm 22 / 22、RoPE 8 / 8，本地 `modal run` 退出码均为 0
- kernel 头文件：`common.cuh`、`linear.cuh`（原 `qwen3_mlp.cu` 的 `linear_kernel`）、`rmsnorm.cuh`、`rope.cuh`（原 `.cu` 中的 kernel 原样移入，加 `launch_*` 函数）
- Qwen3Attention 四件套：
  - `generate_attention_test.py`：第一级 3 个 module (Hq, Hkv, head_dim) = (32, 8, 128)、(16, 8, 128)、(4, 4, 64)；第二级 2 个 module：Qwen3-4B（hidden 2560、32/8 头、head_dim 128、rope_theta 1e6）和小配置（hidden 200、4/2 头、head_dim 64、rope_theta 1e4，hidden ≠ Hq×head_dim、groups=2），q_norm / k_norm 权重为 `randn`。每个 module 5 个 case（seq_len, 各行有效长度）：(1, [1])、(37, [37, 37])、(19, [19, 7, 1])、(300, [300, 251])、(200, [200, 60])；最后一个 case 的短行有 140 个 pad，前两个 KV tile 全是 pad，覆盖 online softmax 从整块被屏蔽的 tile 开始的路径。pad 位置的 k、v（第二级为 hidden_states）乘 100。共 25 个 case
  - `qwen3_attention.cu`：`attention_kernel<D>`，tile Br = Bc = 64，grid = (ceil(L/64), Hq, batch)，每个 block 负责一个 (batch, 头, 64 个 query) 的块，沿 KV tile 循环做 online softmax；causal mask 用 query/key 下标在 kernel 内生成，padding 从 2D mask 读取；被屏蔽的 key 显式取 p = 0，l = 0 的行（pad query）输出 0。`qwen3_attention_core` 只调用融合 kernel；`qwen3_attention` 依次调用 3 次 linear、2 次 RMSNorm、2 次 RoPE、融合 attention、o_proj
  - `run_attention.py`：两个 `run_case`、两个 TOL，依次测两个 class_name
  - `modal_attention.py`
- CPU 重放（kernel 数值方式）：第一级最坏比值 2^-3.58，第二级 2^-3.08，都出现在 2×200 的 case。两种错误实现的最坏比值 / TOL（第一级 TOL 2^-3，第二级 2^-2）：kv_head 错用 `q_head % Hkv` 为 213（第一级）和 84（第二级）；去掉 causal mask 为 69 和 27。适用 case 中的最小比值：第一级 23×TOL，第二级 7.8×TOL（kv_head 错误，小配置 1×1）
- 2026-10-19 `modal run modal_attention.py`（A10，加入 2×200 case 后）：`eager_attention_forward` 15 / 15，最大绝对误差 1.953e-2；`Qwen3Attention` 10 / 10，最大绝对误差 9.766e-3；本地退出码 0

## 阶段 6 产出
- 阶段 5 遗留项：PROGRESS.md 中阶段 5 改为已 merge；TOL 推导新约定写入 CLAUDE.md“工作流”
- 重构：`attention.cuh`、`mlp.cuh`、`attention_inputs.py`（见“重要决定”）。重构后重新生成四个测试库，2026-10-19 在 Modal（A10）上重跑：MLP 16 / 16（最大绝对误差 3.906e-3）、RMSNorm 22 / 22（6.250e-2）、RoPE 8 / 8（3.125e-2）、`eager_attention_forward` 15 / 15（1.953e-2）、`Qwen3Attention` 10 / 10（9.766e-3），本地退出码均为 0，与阶段 5 merge 时相同
- Qwen3DecoderLayer 四件套：
  - `generate_decoder_layer_test.py`：3 个 module：Qwen3-4B（hidden 2560、intermediate 9728、32/8 头、head_dim 128、rope_theta 1e6）、Qwen3-0.6B（取自其 config.json：hidden 1024、intermediate 3072、16/8 头、head_dim 128、rope_theta 1e6、rms_norm_eps 1e-6）、小配置（hidden 200、intermediate 328、4/2 头、head_dim 64、rope_theta 1e4）；eps 都是 1e-6。4 个 RMSNorm 权重都是 `randn`，投影权重乘 2.5。每个 module 5 个 case，与阶段 5 相同（`attention_inputs.MASKS`），pad 位置的 hidden_states 乘 100。共 15 个 case；`decoder_layer_test.db` 为 251,506,688 字节（约 240 MiB），权重每个 module 只存一份
  - `qwen3_decoder_layer.cu`：`add_kernel`（一维，每个 block 1024 个元素，fp32 相加后舍入一次）；`qwen3_decoder_layer` 依次调用 RMSNorm、`launch_qwen3_attention`、add、RMSNorm、`launch_qwen3_mlp`、add
  - `run_decoder_layer.py`：TOL = 2^-3
  - `modal_decoder_layer.py`
- 错误实现检查（CPU 重放，误差比值 / TOL，15 个 case 都适用）：post_attention_layernorm 误用 input_layernorm 的权重，最小 15.8×TOL（小配置 1×1），最大 48.7×TOL；第二个残差加层输入 x，最小 10.3×TOL（小配置 1×1），最大 23.1×TOL
- 2026-10-19 `modal run modal_decoder_layer.py`（A10）：15 / 15 通过，最大绝对误差 1.250e-1（|y| 在 16–32 区间时的 1 个 bf16 ulp），与 CPU 重放的最大绝对误差相同；本地退出码 0

## 阶段 7 产出
- 阶段 6 遗留项：PROGRESS.md 中阶段 6 改为已 merge；阶段划分调整（见“重要决定”）；`runner.py` 在 pad 行非有限而判 FAIL 时注明原因；`qwen3_decoder_layer.cu`、`attention.cuh`、`mlp.cuh` 中没有找到顶格书写的语句（语句行都缩进 4 个空格，续行与左括号对齐），未改动
- 重构：`decoder_layer.cuh`、`layer_init.py`（见“重要决定”）。重构后重新生成五个测试库，2026-10-19 在 Modal（A10）上重跑：MLP 16 / 16（最大绝对误差 3.906e-3）、RMSNorm 22 / 22（6.250e-2）、RoPE 8 / 8（3.125e-2）、`eager_attention_forward` 15 / 15（1.953e-2）、`Qwen3Attention` 10 / 10（9.766e-3）、`Qwen3DecoderLayer` 15 / 15（1.250e-1），本地退出码均为 0，与阶段 6 merge 时相同
- Qwen3ForCausalLM 四件套：
  - `generate_model_test.py`：2 个 module，都是 3 层、vocab_size 1000、`tie_word_embeddings=True`、eps 1e-6：Qwen3-0.6B 的维度（hidden 1024、intermediate 3072、16/8 头、head_dim 128、rope_theta 1e6）和小配置（hidden 200、intermediate 328、4/2 头、head_dim 64、rope_theta 1e4）。每个 module 5 个 case（`attention_inputs.MASKS`）。共 10 个 case；`model_test.db` 为 103,665,664 字节（约 99 MiB），权重每个 module 只存一份
  - `qwen3_model.cu`：`embedding_kernel`；`qwen3_model` 依次调用 embedding、num_layers 次 `launch_qwen3_decoder_layer`、RMSNorm（最后的 norm）、linear（lm_head）
  - `run_model.py`：TOL = 2^-2
  - `modal_model.py`
- 各层 sublayer 与残差的 RMS 之比（CPU 重放，只算有效行，5 个 case 的范围）：
  - 0.6B 维度：第 0 层 attention 0.64–2.76、MLP 0.72–1.65；第 1 层 0.38–0.87、0.41–0.78；第 2 层 0.38–0.61、0.35–0.57
  - 小配置：第 0 层 attention 0.60–3.18、MLP 0.36–1.69；第 1 层 0.45–0.94、0.35–0.76；第 2 层 0.38–0.64、0.49–0.63
- 错误实现检查（CPU 重放，误差比值 / TOL）：所有层都用第 0 层的权重，10 个 case 中最小 11.9×TOL（小配置 1×1），最大 21.2×TOL；漏掉最后的 norm，最小 69.5×TOL（0.6B 维度 1×1），最大 194×TOL；position_ids 用 0..L-1（只适用于有 padding 的 6 个 case），0.3–0.5×TOL，测不出（原因见“重要决定”）
- 2026-10-19 `modal run modal_model.py`（A10）：10 / 10 通过，最大绝对误差 2.500（|logit| 在 128–256 区间时 bf16 ulp 为 1），CPU 重放的最大绝对误差为 2.688；本地退出码 0

## 阶段 8 产出
- 阶段 7 遗留项：PROGRESS.md 中阶段 7 改为已 merge；position_ids 的补记；阶段划分调整；CLAUDE.md“推理与文本生成”的对比标准
- 重构：`model_lib.py`（见“重要决定”）。重构后 2026-10-19 在 Modal（A10）上重跑 `modal run modal_model.py`：10 / 10 通过，最大绝对误差 2.625（重新生成的 `model_test.db`；阶段 7 时为 2.500，CPU 上生成的期望输出与当时不完全相同），本地退出码 0
- 推理服务：
  - `server.py`：`Server(lib_path, model_name)` 加载固定 revision 的 checkpoint、tokenizer（左 padding）和 generation_config；`forward(input_ids, attention_mask, position_ids)` 调用 `model_lib.forward`；`generate(prompts, max_new_tokens)` 按 CLAUDE.md“推理与文本生成”实现（不用 KV cache，每步重算完整序列）；命令行 `python server.py <lib.so> <model> <prompt> ...` 打印生成的文本（32 个新 token）
  - `test_server.py`：一批 4 条真实 prompt（英文 15 token、中文 3 token、chat template（`enable_thinking=False`，中文问题要求一个词回答）24 token、英文 23 token，左 padding 到 24），依次运行 HF fp32、HF bf16（logits + generate）、本实现（logits + generate），每个用完释放显存；D、E 两项测试，退出码表示结果
  - `modal_server.py`：`modal run modal_server.py --model <repo>` 运行 test_server.py；加 `--prompt "<text>"` 时运行 server.py
- 2026-10-19 `modal run modal_server.py`（A10），本地退出码均为 0：
  - Qwen3-0.6B：D 最坏比值 本实现 vs fp32 3.180e-1，HF bf16 vs fp32 2.639e-1，比值 1.205（≤ 2，PASS）；E 4 / 4 条 token ids 一致；chat prompt 在第 2 步生成 eos（“北京”），其他三条生成满 32 步
  - Qwen3-4B：D 最坏比值 本实现 vs fp32 1.846e-1，HF bf16 vs fp32 2.212e-1，比值 0.835（PASS）；E 4 / 4 条一致；chat prompt 在第 3 步生成 eos（“北京。”），其他三条生成满 32 步
  - 峰值显存（`torch.cuda.max_memory_allocated`）：0.6B 为 HF fp32 2.28 GiB、HF bf16 1.26 GiB、本实现 1.54 GiB；4B 为 HF fp32 15.15 GiB、HF bf16 7.70 GiB、本实现 7.69 GiB。4B 的 HF fp32 在 A10 上放得下，不需要改在 CPU 上算

## 阶段 9 产出
- 阶段 8 遗留项：PROGRESS.md 中阶段 8 改为已 merge；阶段 9 计划调整（见“重要决定”）
- 重构：`model.cuh`、`test_inputs.py`。重构后 2026-10-19 在 Modal（A10）上重跑，结果与阶段 8 完全相同：`modal run modal_model.py` 10 / 10（同一个 `model_test.db`，最大绝对误差 2.625）；`modal run modal_server.py`：0.6B D 比值 1.205、E 4 / 4，4B D 比值 0.835、E 4 / 4；本地退出码均为 0
- 新文件：
  - `tokenizer.h`：tokenizer 的加载（tokenizer.json）、encode、decode，基于 tokenizers-cpp 的 C API
  - `qwen3_tokenize.cpp`：F 测试用的 encode / decode 小程序
  - `qwen3_generate.cu`：自包含的生成程序 `qwen3_generate <model_dir> <max_new_tokens> <prompt> ...`。读取 config.json（模型参数）、generation_config.json（eos、pad）、`*.safetensors`（C++ 解析 8 字节头长度 + JSON 头，按 state_dict 名字拷到 GPU，tie 时 lm_head 用 embed_tokens 的指针）、tokenizer.json；每步按当前 (batch, seq_len) 分配中间缓冲区，调用 `launch_qwen3_model`，只把每行最后一个位置的 logits 拷回 host 做 argmax（取第一个最大值，与 torch.argmax 相同）
  - `test_generate.py`：F、G 两项测试，退出码表示结果
  - `modal_generate.py`：`modal run modal_generate.py --model <repo>` 运行 F、G；加 `--prompt "<text>"` 时直接运行 `qwen3_generate`（checkpoint 由 Python 下载到 Volume，不属于程序本身）
- 2026-10-19 `modal run modal_generate.py`（A10），本地退出码均为 0：
  - F（两个模型各 13 条，共用同一个 tokenizer.json 的内容）：13 / 13 encode 与 decode 都一致。文本：英文、中文、中英混合、"1234567"（7 个 token，逐位）、带小数/日期/千分位的数字串、连续空格/换行/制表符/`\r\n`、纯空格、emoji（含肤色修饰和旗帜）、中英文标点、文本中的 `<|im_start|>`、`<|im_end|>`、`<|endoftext|>`、`<think>`、`</think>`（各为单个 token）、apply_chat_template（system + user，enable_thinking=False）的完整 chat 文本、分解形式的 "cafe\u0301"（经 NFC 后 2 个 token）、空字符串
  - G：4 条 prompt 一次运行批量生成，0.6B 与 4B 都是 4 / 4 条 prompt ids、新 token ids、文本与 HF generate（bf16、eager、use_cache=False）完全一致；chat prompt 分别在第 2 步（“北京”）和第 3 步（“北京。”）生成 eos，其他三条生成满 32 步；生成文本与阶段 8 的 E 相同

## 阶段 10 产出
- 阶段 9 遗留项：PROGRESS.md 中阶段 9 改为已 merge
- `benchmark.py`、`modal_benchmark.py`、`benchmark_results.md`（完整结果表）；`server.py` 拆出 `generate_ids`
- 2026-10-19 `modal run modal_benchmark.py`（NVIDIA A100-SXM4-80GB，HF `sdpa`），本地退出码 0。摘要：
  - 单次 forward：本实现比 HF 慢 4.6×（1×128）到 45×（16×2048）；序列越长、batch 越大差距越大。本实现耗时大致与 token 数成正比，seq_len 2048 时还要加上 attention 的平方项（1×2048 为 4.29 s，1×512 为 0.73 s）；HF 在小输入时约 45 ms，受固定开销限制
  - 生成 32 个 token（prompt 128，两边都不用 KV cache）：本实现 4.3 / 5.5 / 6.2 tokens/s（batch 1 / 4 / 16），HF 23.2 / 93.4 / 137.0 tokens/s；耗时比 5.4× / 16.9× / 21.9×

## 阶段 11 产出
- 阶段 10 遗留项：PROGRESS.md 中阶段 10 改为已 merge
- 目录重构（见“重要决定”）：先用一个只含 `git mv` 的提交移动文件，再在下一个提交中修改路径引用（import、docstring 中的运行方式、
  `modal_common.py`、CLAUDE.md）。计算逻辑、kernel、TOL、测试内容都未修改
- 测试库：用新路径重新生成全部 6 个库（`python -m tests.generate_<module>_test build/<module>_test.db`，本地 CPU）；
  同时用重构前的代码（`origin/week7_qwen3_4B_cuTile` 的工作树）在同一台机器上生成一份，三张表逐行比较：6 个库全部相同。
  `decoder_layer_test.db` 251,506,688 字节、`model_test.db` 103,665,664 字节，与阶段 6、7 记录的大小相同
- 2026-10-19 在 Modal 上重跑（A10；benchmark 为 A100-80GB），本地退出码均为 0，结果与之前的记录完全一致：
  - 单模块：MLP 16 / 16（最大绝对误差 3.906e-3）、RMSNorm 22 / 22（6.250e-2）、RoPE 8 / 8（3.125e-2）、`eager_attention_forward` 15 / 15（1.953e-2）、
    `Qwen3Attention` 10 / 10（9.766e-3）、`Qwen3DecoderLayer` 15 / 15（1.250e-1）、`Qwen3ForCausalLM` 10 / 10（2.625）
  - `modal_server`：0.6B D 本实现 vs fp32 3.180e-1、HF bf16 vs fp32 2.639e-1、比值 1.205，E 4 / 4；4B D 1.846e-1、2.212e-1、比值 0.835，E 4 / 4；
    峰值显存与阶段 8 相同
  - `modal_generate`：0.6B 与 4B 都是 F 13 / 13、G 4 / 4
  - `--prompt "北京是中国的"`：`qwen3_generate` 与 `server.py` 的生成文本逐字相同（0.6B、4B 各一次）
  - benchmark（`modal run -m modal_jobs.modal_benchmark`，NVIDIA A100-SXM4-80GB）：9 个 forward 配置和 3 个生成配置全部跑完，退出码 0；计时数字不要求一致，未写入 `benchmark_results.md`

## 待解决
- 未确认事项：CHEATSHEET 中其余标 ⚠ 的写法（bf16 的加载、`transpose`、mma、存储已在阶段 2 验证）
