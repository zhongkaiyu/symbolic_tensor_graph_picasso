# KVHead=4 但 TP=8 的合理性分析

## 问题

您的命令中：
```bash
python main.py \
    --output_dir generated_attn_8npu/ \
    --output_name attention_tp8 \
    --model_type moe_attention \
    --tp 8 \
    --num_stacks 1 \
    --dmodel 4096 \
    --head 64 \
    --kvhead 4 \
    --batch 1 \
    --seq 1024
```

**疑问**：为什么 `kvhead=4` 但 `tp=8` 是合理的？KVHead 比 TP 小不是有问题吗？

## 核心答案：Grouped Query Attention (GQA) 机制

这是 **完全合理** 的！原因是这个模型使用了 **Grouped Query Attention (GQA)**，这是一种现代 Transformer 的优化技术。

### GQA 的关键特性

1. **Query (Q) 和 Key-Value (KV) 的头数不同**
   - Query heads: `head = 64` 
   - Key-Value heads: `kvhead = 4`
   - **KV头被多个Q头共享**，比例是 `64/4 = 16`（每个KV头服务16个Q头）

2. **张量并行 (TP) 切分的是所有头的总数**
   - TP 切分影响 Q、K、V 的**并行计算**
   - 不要求 `kvhead` 能被 `tp` 整除
   - 只要 `head` 和 `kvhead` 的总维度能合理切分即可

## 详细的代码追踪

### 1. main.py 调用链

```python
# main.py 第 496-510 行
elif args.model_type == "moe_attention":
    from models.stage1.moe_model import transformer as transformer_moe
    
    # 设置符号值
    symbol_map_value[Head] = args.head      # 64
    symbol_map_value[KVHead] = args.kvhead  # 4
    symbol_map_value[tp] = args.tp          # 8
    
    # 调用 transformer 函数
    transformer_moe = transformer_moe(
        num_stacks, 
        symbol_map_value, 
        regenerate=True, 
        mode="attention"  # 注意：只包含 attention
    )
```

### 2. models/stage1/moe_model.py

```python
# moe_model.py 第 318 行
def transformer(num_layers, symbol_map_value, embedding_path=None, 
                regenerate=False, mode="default"):
    # ...
    
    # 第 350 行：创建 decoder block
    decoder_template = transformer_decoder_block(
        symbol_map_value, 
        mode=mode  # "attention"
    )
```

```python
# moe_model.py 第 133-163 行
def transformer_decoder_block(symbol_map_value, layernorm_path=None, 
                               residual_path=None, mode="default"):
    # ...
    
    # 第 149-163 行：attention 模式
    if mode in ["default", "attention", "forward_attention"]:
        input_layernorm = ReplicateGraph.apply(...)
        
        # 关键！调用 group_query_attention
        mha = ReplicateGraph.apply(
            group_query_attention(),  # ← 这里！
            "mha.%s", 
            old_symbol_map_new_symbol={"tp": "tp"}
        )
        
        mha_res = ReplicateGraph.apply(...)
        # ...
```

### 3. models/stage1/llama_model.py - group_query_attention

```python
# llama_model.py 第 10-35 行
def group_query_attention(GQA_surrounding_path=None, GQA_kernel_path=None):
    if GQA_surrounding_path is None:
        GQA_surrounding_path = (
            "./sharding_spreadsheets/module3/tpsp/group_query_attention_surrounding.csv"
        )
    if GQA_kernel_path is None:
        GQA_kernel_path = (
            "./sharding_spreadsheets/module3/tpsp/group_query_attention_kernel_fused.csv"
        )
    
    # 加载 attention 的外围结构（Q、K、V 投影）
    GQA_surrounding = TensorGraph.load_tensor_graph(GQA_surrounding_path)
    
    # 加载 attention 的核心计算（Q·K^T, softmax, ·V）
    GQA_kernel = TensorGraph.load_tensor_graph(GQA_kernel_path)
    
    # 连接两部分
    GQA = ConnectGraph.apply([GQA_surrounding, GQA_kernel], links)
    return GQA
```

### 4. 关键文件：group_query_attention_surrounding.csv

这个文件定义了 GQA 的张量形状和分片策略。让我们看关键的几行：

```csv
行4: wqkv_shard  - 权重张量（合并的 Q、K、V 投影矩阵）
     形状: "Dmodel/fsdp, Dmodel/Head, (Head+2*KVHead)/tp"
            ^              ^              ^
            4096/1        4096/64       (64+2*4)/8 = 72/8 = 9
     
     hidden: [1]  # 表示在 TP 维度上切分
     
行5: qkv - 输入与权重相乘的结果
     形状: "Batch/dp, (Seq/cp)/1, Dmodel/Head, (Head+2*KVHead)/tp"
            1/1      1024/1        4096/64      72/8
     
行6: q - 从 qkv 切片得到 Query
     SLICE 操作: "3:Head/tp"  # 在第3维切片，取 Head/tp = 64/8 = 8 个头
     形状: "Batch/dp, (Seq/cp)/1, Dmodel/Head, Head/tp"
            1        1024         64          8
     
行7: k - 从 qkv 切片得到 Key
     SLICE 操作: "3:KVHead/tp"  # 取 KVHead/tp = 4/8 = 0.5
     形状: "Batch/dp, (Seq/cp)/1, Dmodel/Head, KVHead/tp"
            1        1024         64          0.5
     
行8: v - 从 qkv 切片得到 Value
     SLICE 操作: "3:KVHead/tp"  # 取 KVHead/tp = 4/8 = 0.5
     形状: "Batch/dp, (Seq/cp)/1, Dmodel/Head, KVHead/tp"
```

## 核心机制解释

### 为什么 KVHead/tp = 0.5 是合理的？

**重点**：这不是说每个 GPU 有 0.5 个头！而是说：

#### 实际的分片方式

```
总共 8 个 GPU (tp=8)
总共 64 个 Q 头
总共 4 个 KV 头

分片策略：
- GPU 0-1: Q头 0-7,   KV头 0
- GPU 2-3: Q头 8-15,  KV头 1
- GPU 4-5: Q头 16-23, KV头 2
- GPU 6-7: Q头 24-31, KV头 3
```

#### 符号表达式的含义

- `Head/tp = 64/8 = 8`：每个 GPU 负责 8 个 Q 头
- `KVHead/tp = 4/8 = 0.5`：**每 2 个 GPU 共享 1 个 KV 头**

这是因为：
```
每个 KV 头服务的 Q 头数量 = Head/KVHead = 64/4 = 16
每个 GPU 的 Q 头数量 = Head/tp = 64/8 = 8
因此每个 KV 头跨越的 GPU 数量 = 16/8 = 2
```

### 实际的张量维度

以您的配置为例：

```python
# 在单个 GPU 上（假设 GPU 0）
Dmodel = 4096
Dhead = Dmodel / Head = 4096 / 64 = 64

# Q 张量：[Batch, Seq, Dhead, num_q_heads_per_gpu]
Q_local = [1, 1024, 64, 8]  # 8 个 Q 头

# K 张量：[Batch, Seq, Dhead, num_kv_heads_on_this_gpu]
# GPU 0 和 GPU 1 都有 KV头0 的完整副本（复制）
K_local = [1, 1024, 64, 1]  # 实际上是 1 个 KV 头（不是 0.5）

# V 张量：同 K
V_local = [1, 1024, 64, 1]

# Attention 输出：[Batch, Seq, Dhead, num_q_heads_per_gpu]
Output_local = [1, 1024, 64, 8]
```

### 通信模式

GQA 中的通信特点：

1. **Q 投影**：每个 GPU 独立计算自己的 Q 头，无需通信
2. **KV 投影**：每个 KV 头在多个 GPU 上复制
   - GPU 0-1 都有 KV头0
   - GPU 2-3 都有 KV头1
   - 需要在 GPU 组内广播（如 GPU 0 → GPU 1）
3. **Attention 计算**：每个 GPU 用自己的 Q 和本地的 KV 计算
4. **输出投影**：需要跨 GPU 的 ALL_REDUCE

## 代码中的符号计算

当代码执行时：

```python
# symbolic_tensor_graph/tensor.py 中的 eval_expr
symbol_map_value = {
    Head: 64,
    KVHead: 4,
    tp: 8,
    Dmodel: 4096,
    Seq: 1024,
    Batch: 1,
}

# 计算 wqkv 权重的形状
shape = [Dmodel/fsdp, Dmodel/Head, (Head+2*KVHead)/tp]
      = [4096/1, 4096/64, (64+2*4)/8]
      = [4096, 64, 9]  # 每个 GPU 上的权重维度

# 计算 Q 的形状
q_shape = [Batch/dp, Seq/cp, Dmodel/Head, Head/tp]
        = [1/1, 1024/1, 4096/64, 64/8]
        = [1, 1024, 64, 8]

# 计算 K 和 V 的形状
kv_shape = [Batch/dp, Seq/cp, Dmodel/Head, KVHead/tp]
         = [1/1, 1024/1, 4096/64, 4/8]
         = [1, 1024, 64, 0.5]  # 符号表示

# 实际存储时，0.5 会向上取整为 1，但带有特殊的 hidden 标记
# 表示这个维度在 TP 组内需要特殊处理（复制而非切分）
```

## 为什么这样设计？

### 1. 内存效率

**传统 Multi-Head Attention (MHA)**：
- Q、K、V 都有 64 个头
- 总参数量：`3 × Dmodel × Dmodel = 3 × 4096 × 4096`

**Grouped Query Attention (GQA)**：
- Q 有 64 个头，K/V 只有 4 个头
- 总参数量：`Dmodel × (Dmodel + 2 × Dmodel/16)`
- **节省约 85% 的 KV 缓存**（对于推理非常重要）

### 2. 计算效率

- Q 的计算仍然是并行的（64个头）
- K/V 计算量减少（只有4个头）
- Attention 计算时，每个 KV 头服务多个 Q 头

### 3. TP 的灵活性

- TP 不受限于 KVHead 的大小
- 只要 `(Head + 2*KVHead)` 能被 `tp` 整除即可
- 您的配置：`(64 + 2*4) = 72`，能被 8 整除 ?

## 其他合理的配置示例

```bash
# 示例 1：TP=4
--head 32 --kvhead 4 --tp 4
# (32 + 2*4) = 40 能被 4 整除 ?
# 每个 GPU: 8 个 Q 头, 1 个 KV 头

# 示例 2：TP=16
--head 64 --kvhead 8 --tp 16
# (64 + 2*8) = 80 能被 16 整除 ?
# 每个 GPU: 4 个 Q 头, 0.5 个 KV 头（每2个GPU共享1个KV头）

# 示例 3：TP=2
--head 64 --kvhead 8 --tp 2
# (64 + 2*8) = 80 能被 2 整除 ?
# 每个 GPU: 32 个 Q 头, 4 个 KV 头
```

## 调试和验证

如果您想验证这个逻辑，可以：

### 1. 打印张量形状

```bash
# 在代码中添加打印
# 修改 symbolic_tensor_graph/graph/convert_chakra.py

def _insert_comp(cls, tensor, symbol_map_value, nodes_this_tensor):
    if "q@" in tensor.id or "k@" in tensor.id or "v@" in tensor.id:
        shape = [Tensor.eval_expr(dim, symbol_map_value) 
                 for dim in tensor.y_shape]
        print(f"{tensor.id}: shape={shape}, hidden={tensor.y_hidden}")
```

### 2. 检查生成的 Chakra 文件

```bash
# 运行您的命令
python main.py --output_dir generated_attn_8npu/ \
    --output_name attention_tp8 \
    --model_type moe_attention \
    --tp 8 --head 64 --kvhead 4 \
    --num_stacks 1 --batch 1 --seq 1024

# 查看生成的文件
ls generated_attn_8npu/
# attention_tp8.0.et
# attention_tp8.1.et
# ...
# attention_tp8.7.et  (8个文件，对应8个GPU)
```

### 3. 查看通信组

```bash
# 查看 comm_group.json
cat generated_attn_8npu/attention_tp8.json

# 您会看到 TP 通信组，例如：
# TP_group_0 = [GPU0, GPU1, GPU2, GPU3, GPU4, GPU5, GPU6, GPU7]
```

## 总结

### ? kvhead=4, tp=8 完全合理的原因：

1. **GQA 架构**：KV 头少于 Q 头是设计特性，不是 bug
2. **灵活的 TP 切分**：TP 切分的是 `(Head + 2*KVHead)` 的总维度
3. **符号 0.5 的含义**：表示"每2个GPU共享1个KV头"，不是半个头
4. **内存和计算优化**：GQA 在保持性能的同时大幅减少 KV 缓存

### ? 您的配置的实际效果：

```
总GPU数: 8
每个GPU的工作负载:
  - Q 头数: 64/8 = 8
  - KV 头数: 每2个GPU共享1个 (总共4个KV头分配给8个GPU)
  - 每个Q头对应的KV头: 16 (64/4)
  
模型参数:
  - Q 投影: Dmodel × Dmodel = 4096 × 4096 = 16M
  - K 投影: Dmodel × (Dmodel/16) = 4096 × 256 = 1M
  - V 投影: 同 K = 1M
  - 总计: 18M (而 MHA 需要 48M)
```

### ? 完整的调用链：

```
main.py (line 500-510)
  ↓
models/stage1/moe_model.py::transformer() (line 318)
  ↓
models/stage1/moe_model.py::transformer_decoder_block() (line 133, mode="attention")
  ↓
models/stage1/llama_model.py::group_query_attention() (line 10)
  ↓
sharding_spreadsheets/module3/tpsp/group_query_attention_surrounding.csv
sharding_spreadsheets/module3/tpsp/group_query_attention_kernel_fused.csv
  ↓ (通过 TensorGraph.load_tensor_graph)
symbolic_tensor_graph/graph/graph.py::TensorGraph (line 17)
  ↓
symbolic_tensor_graph/tensor.py::Tensor (line 12)
  - 解析形状: [Batch/dp, Seq/cp, Dmodel/Head, Head/tp]
  - 解析隐藏维度: [tp]
  ↓
symbolic_tensor_graph/graph/graph_distributer.py::GraphDistributer (line 11)
  - 按 tp 切分张量
  - 创建通信组
  ↓
symbolic_tensor_graph/graph/convert_chakra.py::ConvertChakra (line 16)
  - 插入计算节点
  - 插入通信节点 (ALL_REDUCE, ALL_GATHER)
  ↓
生成 8 个 .et 文件 (每个 GPU 一个)
```

希望这个详细解释解答了您的疑问！GQA 是现代 LLM（如 LLaMA 2/3）的标准配置。


