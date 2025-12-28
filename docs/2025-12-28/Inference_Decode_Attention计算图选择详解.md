# Inference Decode阶段Attention计算图选择流程详解

本文档详细说明当你想要模拟 **inference decode阶段attention** 时，程序是如何选择各个部分计算图的。

---

## ? 快速答案

如果你想模拟 **inference decode阶段的attention**，使用以下命令：

```bash
python3 main.py \
    --model_type forward_attention \
    --tpsp \
    --dp 1 --tp 4 --sp 1 --ep 1 --pp 1 \
    --num_stacks 24 \
    --batch 1 --seq 1 \
    --dmodel 4096 --dff 16384 --n_head 32 \
    --output_dir output/decode_attention
```

---

## ? 计算图选择流程

### 第1步：main.py 根据 `--model_type` 参数选择模式

```python:587:599:main.py
elif args.model_type == "forward_attention":
    from models.stage1.moe_model import transformer as transformer_moe

    assert args.tpsp
    print("=" * 60)
    print("FORWARD-ONLY ATTENTION MODEL (No Backward Pass)")
    print("=" * 60)
    # Set MoE-related symbols to safe values
    symbol_map_value[ep] = 1
    symbol_map_value[Experts] = 1
    symbol_map_value[KExperts] = 1
    
    transformer_moe = transformer_moe(num_stacks, symbol_map_value, regenerate=True, mode="forward_attention")
```

**关键点**:
- `--model_type forward_attention` 触发此分支
- 调用 `models.stage1.moe_model.transformer()` 函数
- **传递 `mode="forward_attention"` 参数**

---

### 第2步：moe_model.transformer() 组装整体模型结构

```python:318:363:models/stage1/moe_model.py
def transformer(num_layers, symbol_map_value, embedding_path=None, regenerate=False, mode="default"):
    """
    mode: "default" (both attention and FFN), "attention" (only attention), "ffn" (only FFN),
          "forward_attention" (forward-only attention, no backward pass/gradients)
    """
    # ... 省略embedding加载 ...
    
    decoder_template = transformer_decoder_block(symbol_map_value, mode=mode)
    decoders = transformer_decoders(num_layers, decoder_template, mode=mode)

    links = dict()
    
    # For forward_attention mode, only connect forward path (no gradients)
    if mode == "forward_attention":
        links["in_emb.y"] = "transformer.0.input_norm.x"
        # Connect final post-attention norm output to output embedding
        links[f"transformer.{num_layers-1}.post_attn_norm.y"] = "out_emb.x"
        transformer = ConnectGraph.apply([decoders, in_emb, out_emb], links)
        # No loss, no backward - pure forward inference
        transformer.save_tensor_graph(cache_filename)
        return transformer
```

**选择的组件**:
1. ? `in_emb` (输入embedding) - 从 `./sharding_spreadsheets/module3/tpsp_moe/embedding.csv`
2. ? `decoders` (多层decoder blocks) - 由 `transformer_decoder_block()` 生成
3. ? `out_emb` (输出embedding) - 从 `./sharding_spreadsheets/module3/tpsp_moe/embedding.csv`
4. ? **不包含** `loss` (损失函数) - 因为是forward-only

**连接方式**:
- 只连接前向路径
- **不连接梯度路径** (没有 `dx`, `dy` 等)

---

### 第3步：transformer_decoder_block() 选择decoder内部组件

```python:133:254:models/stage1/moe_model.py
def transformer_decoder_block(
    symbol_map_value, layernorm_path=None, residual_path=None, mode="default"
):
    """
    mode: "default" (both attention and FFN), "attention" (only attention), "ffn" (only FFN),
          "forward_attention" (forward-only attention, no backward pass)
    """
    components = []
    links = dict()

    # Build attention components if mode is "default", "attention", or "forward_attention"
    if mode in ["default", "attention", "forward_attention"]:
        input_layernorm = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph(layernorm_path),
            "input_norm.%s",
            old_symbol_map_new_symbol={"tp": "tp"},
        )
        mha = ReplicateGraph.apply(
            group_query_attention(), "mha.%s", old_symbol_map_new_symbol={"tp": "tp"}
        )
        mha_res = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph(residual_path),
            "mha_res.%s",
            old_symbol_map_new_symbol={"tp": "tp"},
        )
        components.extend([input_layernorm, mha, mha_res])

        # Forward path connections (all modes)
        links["input_norm.y"] = "mha.x"
        links["mha.o"] = "mha_res.x1"
        links["input_norm.x"] = "mha_res.x2"
        
        # Gradient connections (skip for forward_attention)
        if mode != "forward_attention":
            links["mha_res.dx1"] = "mha.do"

    # For forward_attention mode, terminate after attention residual + post-attn norm (no FFN/residual add)
    if mode == "forward_attention":
        post_layernorm = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph(layernorm_path),
            "post_attn_norm.%s",
            old_symbol_map_new_symbol={"tp": "tp"},
        )
        components.append(post_layernorm)
        links["mha_res.y"] = "post_attn_norm.x"
        # No residual add beyond attention; next block consumes post_attn_norm.y
        
    # ...
    
    # For forward_attention mode, skip all gradient handling
    if mode == "forward_attention":
        # No gradient connections needed - pure forward pass
        # Skip FSDPWeightGradManager too
        return decoder_block
```

**选择的组件** (当 `mode="forward_attention"` 时):

1. ? **input_layernorm** - 从 `./sharding_spreadsheets/module3/tpsp_moe/layer_norm.csv`
2. ? **mha** (Multi-Head Attention) - 调用 `group_query_attention()` 获取
3. ? **mha_res** (Attention残差连接) - 从 `./sharding_spreadsheets/module3/tpsp_moe/residual.csv`
4. ? **post_layernorm** - 从 `./sharding_spreadsheets/module3/tpsp_moe/layer_norm.csv`
5. ? **不包含** FFN (Feed Forward Network)
6. ? **不包含** 梯度计算节点

**连接方式**:
```
input_layernorm → mha → mha_res → post_layernorm
```

---

### 第4步：group_query_attention() 选择attention内部实现

`group_query_attention()` 定义在 `models/stage1/llama_model.py`：

```python
def group_query_attention(
    layernorm_path=None,
    qkv_linear_path=None,
    o_linear_path=None,
    qkv_kernel_path=None,
):
    if layernorm_path is None:
        layernorm_path = "./sharding_spreadsheets/module3/tpsp_gpt/layer_norm.csv"
    if qkv_linear_path is None:
        qkv_linear_path = "./sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_surrounding.csv"
    if o_linear_path is None:
        o_linear_path = qkv_linear_path
    if qkv_kernel_path is None:
        qkv_kernel_path = "./sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_kernel_fused.csv"

    # Load and connect these components
    surrounding = TensorGraph.load_tensor_graph(qkv_linear_path)
    kernel = TensorGraph.load_tensor_graph(qkv_kernel_path)
    
    # Connect them
    return ConnectGraph.apply([surrounding, kernel], {"attn": "qkv"})
```

**选择的CSV文件**:

1. ? **group_query_attention_surrounding.csv** - QKV投影和输出投影
   - 路径: `./sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_surrounding.csv`
   - 包含: Q/K/V投影矩阵、输出投影矩阵

2. ? **group_query_attention_kernel_fused.csv** - Attention核心计算
   - 路径: `./sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_kernel_fused.csv`
   - 包含: Q@K^T, Softmax, Attention@V

---

## ? 完整的CSV文件选择列表

当 `--model_type forward_attention` 时，程序使用以下CSV文件：

### 1. Embedding层
```
./sharding_spreadsheets/module3/tpsp_moe/embedding.csv  (输入embedding)
./sharding_spreadsheets/module3/tpsp_moe/embedding.csv  (输出embedding)
```

### 2. 每个Decoder Block (重复 num_stacks 次)

#### a. Layer Normalization (2次)
```
./sharding_spreadsheets/module3/tpsp_moe/layer_norm.csv  (input_layernorm)
./sharding_spreadsheets/module3/tpsp_moe/layer_norm.csv  (post_layernorm)
```

#### b. Multi-Head Attention
```
./sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_surrounding.csv
./sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_kernel_fused.csv
```

#### c. Residual Connection
```
./sharding_spreadsheets/module3/tpsp_moe/residual.csv  (mha_res)
```

### 3. 不包含的部分

? **不使用以下CSV** (因为是forward-only attention):
- `llama_feed_forward_network.csv` (FFN)
- `expert_wrapper.csv` (MoE专家包装)
- `moe_frame.csv` (MoE框架)
- `loss.csv` (损失函数)
- 所有梯度计算相关的CSV

---

## ? 程序选择逻辑总结

```
main.py (--model_type forward_attention)
   ↓
models/stage1/moe_model.py::transformer(mode="forward_attention")
   ↓
   ├─ in_emb: embedding.csv
   ├─ decoders (num_stacks层):
   │    ↓
   │    transformer_decoder_block(mode="forward_attention")
   │       ↓
   │       ├─ input_norm: layer_norm.csv
   │       ├─ mha: group_query_attention()
   │       │    ↓
   │       │    ├─ surrounding: group_query_attention_surrounding.csv
   │       │    └─ kernel: group_query_attention_kernel_fused.csv
   │       ├─ mha_res: residual.csv
   │       └─ post_attn_norm: layer_norm.csv
   │
   └─ out_emb: embedding.csv
```

---

## ? 关键决策点

### 决策1: 哪个文件控制整体流程?
**答案**: `main.py`

- 通过 `--model_type` 参数选择模式
- 第587行开始的 `elif args.model_type == "forward_attention":` 分支

### 决策2: 哪个函数选择decoder内部组件?
**答案**: `models/stage1/moe_model.py::transformer_decoder_block()`

- 第133行开始的函数定义
- 通过 `mode` 参数控制包含哪些组件
- 第149行: `if mode in ["default", "attention", "forward_attention"]:` 决定是否包含attention
- 第175行: `if mode == "forward_attention":` 决定是否跳过FFN
- 第250行: `if mode == "forward_attention": return decoder_block` 跳过梯度处理

### 决策3: 哪个函数选择attention的CSV文件?
**答案**: `models/stage1/llama_model.py::group_query_attention()`

- 选择 `group_query_attention_surrounding.csv` (QKV投影)
- 选择 `group_query_attention_kernel_fused.csv` (Attention计算)

---

## ? 如何修改选择的CSV文件

### 修改attention实现

编辑 `models/stage1/llama_model.py::group_query_attention()`:

```python
def group_query_attention(...):
    # 修改这里的默认路径
    if qkv_kernel_path is None:
        qkv_kernel_path = "./sharding_spreadsheets/module3/tpsp_gpt/你的自定义_kernel.csv"
```

### 添加KV Cache支持

修改 `models/stage1/moe_model.py::transformer_decoder_block()`:

```python
if mode == "forward_attention":
    # 添加KV cache CSV
    kv_cache = TensorGraph.load_tensor_graph("你的kv_cache.csv")
    components.append(kv_cache)
    links["mha.k"] = "kv_cache.k_cache"
    links["mha.v"] = "kv_cache.v_cache"
```

### 使用不同的attention kernel

在调用时传递参数：

```python
mha = ReplicateGraph.apply(
    group_query_attention(
        qkv_kernel_path="./sharding_spreadsheets/自定义路径/custom_kernel.csv"
    ),
    "mha.%s"
)
```

---

## ? 完整流程示例

### 输入命令
```bash
python3 main.py --model_type forward_attention --num_stacks 2
```

### 程序执行流程

1. **main.py:587** - 检测到 `model_type == "forward_attention"`
2. **main.py:599** - 调用 `transformer_moe(2, symbol_map_value, mode="forward_attention")`
3. **moe_model.py:318** - `transformer()` 开始组装
4. **moe_model.py:350** - 调用 `transformer_decoder_block(mode="forward_attention")`
5. **moe_model.py:149** - 包含attention组件 (因为mode包含"forward_attention")
6. **moe_model.py:156** - 调用 `group_query_attention()` 获取attention
7. **llama_model.py** - 加载以下CSV:
   - `group_query_attention_surrounding.csv`
   - `group_query_attention_kernel_fused.csv`
8. **moe_model.py:175** - 添加post_layernorm，**不添加FFN**
9. **moe_model.py:250** - 跳过梯度处理，直接返回
10. **moe_model.py:351** - 用decoder_template创建 `num_stacks=2` 层decoders
11. **moe_model.py:356-362** - 连接in_emb → decoders → out_emb (**无loss**)
12. **main.py:632-638** - GraphDistributer分发到多个ranks
13. **main.py:648-655** - BundledConvertChakra转换为Chakra格式
14. **main.py:662** - 输出ET文件

### 生成的计算图结构

```
in_emb
  ↓
transformer.0.input_norm
  ↓
transformer.0.mha (surrounding + kernel_fused)
  ↓
transformer.0.mha_res
  ↓
transformer.0.post_attn_norm
  ↓
transformer.1.input_norm
  ↓
transformer.1.mha (surrounding + kernel_fused)
  ↓
transformer.1.mha_res
  ↓
transformer.1.post_attn_norm
  ↓
out_emb
```

**无梯度、无FFN、无Loss！**

---

## ? 总结

### 三层选择机制

1. **模式选择** (`main.py`) - 由 `--model_type` 决定
2. **组件选择** (`moe_model.py`) - 由 `mode` 参数决定包含哪些模块
3. **CSV文件选择** (`llama_model.py`) - 具体的CSV路径定义

### 关键参数

- `--model_type forward_attention` → 前向推理attention模式
- `mode="forward_attention"` → 传递给decoder_block函数
- `qkv_kernel_path` → 控制使用哪个attention kernel CSV

### 如果要修改

- **换attention实现**: 修改 `llama_model.py::group_query_attention()` 中的默认路径
- **添加新组件**: 在 `moe_model.py::transformer_decoder_block()` 中添加
- **改变连接方式**: 修改 `links` 字典

---

**文档生成日期**: 2025-12-28  
**相关文件**: 
- `main.py`
- `models/stage1/moe_model.py`
- `models/stage1/llama_model.py`

