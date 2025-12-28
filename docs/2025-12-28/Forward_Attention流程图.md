# Forward Attention模式计算图选择流程图

```
┌─────────────────────────────────────────────────────────────┐
│  Step 1: 命令行参数                                         │
│  python3 main.py --model_type forward_attention             │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ↓
┌─────────────────────────────────────────────────────────────┐
│  Step 2: main.py (line 587)                                │
│  if args.model_type == "forward_attention":                 │
│     transformer_moe(mode="forward_attention")               │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ↓
┌─────────────────────────────────────────────────────────────┐
│  Step 3: moe_model.py::transformer()                       │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ 组装整体结构:                                      │   │
│  │  in_emb ← embedding.csv                            │   │
│  │  decoders ← transformer_decoder_block(mode=...)    │   │
│  │  out_emb ← embedding.csv                           │   │
│  │  NO loss.csv (forward-only!)                       │   │
│  └─────────────────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ↓
┌─────────────────────────────────────────────────────────────┐
│  Step 4: moe_model.py::transformer_decoder_block()         │
│  if mode == "forward_attention":                           │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ Decoder Block组件:                                  │   │
│  │                                                     │   │
│  │  ? input_layernorm ← layer_norm.csv               │   │
│  │  ? mha ← group_query_attention()                  │   │
│  │  ? mha_res ← residual.csv                         │   │
│  │  ? post_layernorm ← layer_norm.csv                │   │
│  │                                                     │   │
│  │  ? NO FFN (feed_forward_network)                  │   │
│  │  ? NO gradient nodes                              │   │
│  └─────────────────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ↓
┌─────────────────────────────────────────────────────────────┐
│  Step 5: llama_model.py::group_query_attention()           │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ Attention内部实现:                                  │   │
│  │                                                     │   │
│  │  ? surrounding ←                                   │   │
│  │     group_query_attention_surrounding.csv          │   │
│  │     (QKV投影 + 输出投影)                           │   │
│  │                                                     │   │
│  │  ? kernel ←                                        │   │
│  │     group_query_attention_kernel_fused.csv         │   │
│  │     (Q@K^T, Softmax, @V)                           │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## 最终生成的计算图结构

```
┌──────────────────────────────────────────────────────┐
│  in_emb (embedding.csv)                              │
└───────────────────┬──────────────────────────────────┘
                    │
                    ↓
┌──────────────────────────────────────────────────────┐
│  Decoder Block 0                                     │
│  ┌────────────────────────────────────────────────┐  │
│  │ input_norm (layer_norm.csv)                    │  │
│  └──────────┬─────────────────────────────────────┘  │
│             ↓                                         │
│  ┌────────────────────────────────────────────────┐  │
│  │ mha                                            │  │
│  │  ┌──────────────────────────────────────────┐ │  │
│  │  │ surrounding.csv:                         │ │  │
│  │  │  - QKV projection                        │ │  │
│  │  │  - Output projection                     │ │  │
│  │  └───────────┬──────────────────────────────┘ │  │
│  │              ↓                                 │  │
│  │  ┌──────────────────────────────────────────┐ │  │
│  │  │ kernel_fused.csv:                        │ │  │
│  │  │  - Q @ K^T                               │ │  │
│  │  │  - Softmax                               │ │  │
│  │  │  - @ V                                   │ │  │
│  │  └──────────────────────────────────────────┘ │  │
│  └──────────┬─────────────────────────────────────┘  │
│             ↓                                         │
│  ┌────────────────────────────────────────────────┐  │
│  │ mha_res (residual.csv)                         │  │
│  │  y = mha.o + input_norm.x                      │  │
│  └──────────┬─────────────────────────────────────┘  │
│             ↓                                         │
│  ┌────────────────────────────────────────────────┐  │
│  │ post_attn_norm (layer_norm.csv)                │  │
│  └──────────┬─────────────────────────────────────┘  │
└─────────────┼─────────────────────────────────────────┘
              │
              ↓
┌──────────────────────────────────────────────────────┐
│  Decoder Block 1, 2, ..., num_stacks-1               │
│  (相同结构重复)                                      │
└───────────────────┬──────────────────────────────────┘
                    │
                    ↓
┌──────────────────────────────────────────────────────┐
│  out_emb (embedding.csv)                             │
└──────────────────────────────────────────────────────┘

注意: 无梯度反向传播! 无FFN! 无Loss!
```

---

## CSV文件使用清单

### 每个模型使用的CSV文件

| 组件 | CSV文件 | 位置 | 使用次数 |
|------|---------|------|----------|
| **Input Embedding** | `embedding.csv` | `sharding_spreadsheets/module3/tpsp_moe/` | 1 |
| **Output Embedding** | `embedding.csv` | `sharding_spreadsheets/module3/tpsp_moe/` | 1 |
| **Input LayerNorm** | `layer_norm.csv` | `sharding_spreadsheets/module3/tpsp_moe/` | num_stacks |
| **Post-Attn LayerNorm** | `layer_norm.csv` | `sharding_spreadsheets/module3/tpsp_moe/` | num_stacks |
| **Attention Surrounding** | `group_query_attention_surrounding.csv` | `sharding_spreadsheets/module3/tpsp_gpt/` | num_stacks |
| **Attention Kernel** | `group_query_attention_kernel_fused.csv` | `sharding_spreadsheets/module3/tpsp_gpt/` | num_stacks |
| **MHA Residual** | `residual.csv` | `sharding_spreadsheets/module3/tpsp_moe/` | num_stacks |

### 总计 (假设 num_stacks=24)

- `embedding.csv`: 2次
- `layer_norm.csv`: 48次 (24 input + 24 post)
- `group_query_attention_surrounding.csv`: 24次
- `group_query_attention_kernel_fused.csv`: 24次
- `residual.csv`: 24次

**总共: 122个CSV文件实例，但只有5种不同的CSV模板**

---

## 不同模式对比

| 模式 | Attention | FFN | Gradients | Loss | 用途 |
|------|-----------|-----|-----------|------|------|
| `default` | ? | ? | ? | ? | 完整训练 |
| `attention` | ? | ? | ? | ? | 只训练attention |
| `ffn` | ? | ? | ? | ? | 只训练FFN |
| `forward_attention` | ? | ? | ? | ? | **Inference decode** |
| `moe_attention` | ? | ? | ? | ? | MoE attention训练 |
| `moe_ffn` | ? | ? | ? | ? | MoE FFN训练 |

---

## 代码追踪表

| 行号 | 文件 | 函数/分支 | 作用 |
|------|------|-----------|------|
| 587 | main.py | `if model_type == "forward_attention"` | 触发forward-only模式 |
| 599 | main.py | `transformer_moe(mode=...)` | 调用模型构建函数 |
| 318 | moe_model.py | `transformer()` | 组装整体结构 |
| 350 | moe_model.py | `decoder_template = ...` | 创建decoder模板 |
| 133 | moe_model.py | `transformer_decoder_block()` | 构建单个decoder |
| 149 | moe_model.py | `if mode in [..., "forward_attention"]` | 包含attention组件 |
| 156 | moe_model.py | `mha = group_query_attention()` | 获取attention实现 |
| 175 | moe_model.py | `if mode == "forward_attention"` | 添加post_norm，跳过FFN |
| 250 | moe_model.py | `return decoder_block` | 跳过梯度处理 |
| 356 | moe_model.py | `if mode == "forward_attention"` | 连接forward路径，跳过loss |
| - | llama_model.py | `group_query_attention()` | 加载attention CSV文件 |

---

## 修改指南

### 如何使用不同的attention kernel?

**方法1: 修改默认路径**

编辑 `models/stage1/llama_model.py`:

```python
def group_query_attention(...):
    if qkv_kernel_path is None:
        # 修改这里
        qkv_kernel_path = "./sharding_spreadsheets/module3/tpsp_gpt/你的kernel.csv"
```

**方法2: 传递参数**

编辑 `models/stage1/moe_model.py::transformer_decoder_block()`:

```python
mha = ReplicateGraph.apply(
    group_query_attention(
        qkv_kernel_path="自定义路径/custom_kernel.csv"
    ),
    "mha.%s"
)
```

### 如何添加KV Cache?

在 `moe_model.py::transformer_decoder_block()` 的第175-183行之间添加:

```python
if mode == "forward_attention":
    # 现有的post_layernorm代码...
    
    # 添加KV cache
    kv_cache_concat = TensorGraph.load_tensor_graph(
        "./sharding_spreadsheets/自定义/kv_cache_concat.csv"
    )
    components.append(kv_cache_concat)
    
    # 连接K cache
    links["kv_cache.k_prev"] = "mha.k"  # 假设mha输出K
    links["kv_cache.k_new"] = "..."
    # 连接V cache
    links["kv_cache.v_prev"] = "mha.v"
    links["kv_cache.v_new"] = "..."
```

---

**文档日期**: 2025-12-28  
**配套文档**: `Inference_Decode_Attention计算图选择详解.md`

