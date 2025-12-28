# TP 在 GQA 中的权重复制机制详解

## 问题：KVHead=4 < tp=8 如何实现？

在 Grouped Query Attention (GQA) 中，当 `KVHead < tp` 时（例如 `kvhead=4, tp=8`），会出现 `KVHead/tp = 0.5 < 1` 的情况。这看起来不合理，但 STG 通过 **权重复制（Weight Replication）** 机制优雅地解决了这个问题。

## 核心机制：权重复制 + 内部广播

### 1. 权重分配策略

```
总共 4 个 KV heads，8 个 TP ranks
→ 每个 KV head 被复制到 tp/KVHead = 8/4 = 2 个 ranks

Rank 0, 1 → 共享 KV head 0
Rank 2, 3 → 共享 KV head 1
Rank 4, 5 → 共享 KV head 2
Rank 6, 7 → 共享 KV head 3
```

**实际权重分配**:
```
┌─────────┬──────────────┬──────────────┬──────────────┐
│ TP Rank │  Q heads     │  K head      │  V head      │
├─────────┼──────────────┼──────────────┼──────────────┤
│ Rank 0  │ Q[0:8]       │ K[0] (复制)  │ V[0] (复制)  │
│ Rank 1  │ Q[8:16]      │ K[0] (复制)  │ V[0] (复制)  │
│ Rank 2  │ Q[16:24]     │ K[1] (复制)  │ V[1] (复制)  │
│ Rank 3  │ Q[24:32]     │ K[1] (复制)  │ V[1] (复制)  │
│ Rank 4  │ Q[32:40]     │ K[2] (复制)  │ V[2] (复制)  │
│ Rank 5  │ Q[40:48]     │ K[2] (复制)  │ V[2] (复制)  │
│ Rank 6  │ Q[48:56]     │ K[3] (复制)  │ V[3] (复制)  │
│ Rank 7  │ Q[56:64]     │ K[3] (复制)  │ V[3] (复制)  │
└─────────┴──────────────┴──────────────┴──────────────┘
```

### 2. CSV 定义中的体现

#### group_query_attention_surrounding.csv

```csv
行3: wqkv - QKV 权重
shape: "Dmodel, Dmodel/Head, (Head+2*KVHead)/tp"
       = [4096, 64, (64+2*4)/8]
       = [4096, 64, 9]
         ├─ 8 个 Q heads
         └─ 1 个 KV pair (K + V)

行6-7: k, v - 切分后的 K, V
SLICE: "3:KVHead/tp"
       = KVHead/tp = 4/8 = 0.5
```

**关键理解**:
- `KVHead/tp = 0.5` 在符号层面是允许的
- 这个 0.5 表示"半个 head"，实际含义是：权重在该维度被复制

### 3. Broadcast 操作

#### group_query_attention_kernel_fused.csv

```csv
行5-6: k2, v2 - Broadcast K, V
op_type: B (Broadcast)
op_attr: 3*Head/KVHead = 3*64/4 = 48

含义: 将 K/V 在 head 维度广播 Head/KVHead = 16 倍
```

**Broadcast 流程**:

```
输入 k: [Batch, Seq, Dmodel/Head, KVHead/tp]
        [1, 1024, 64, 0.5]  # 符号维度

↓ Broadcast (factor = Head/KVHead = 64/4 = 16)

输出 k2: [Batch, Seq, Dmodel/Head, Head/tp]
         [1, 1024, 64, 8]  # 实际计算维度
```

**实际含义**:
- 每个 rank 有 0.5 个 KV head（即与另一个 rank 共享）
- 通过 Broadcast，将这 0.5 个 head 复制 16 次
- 最终得到 8 个有效的 KV heads，匹配 8 个 Q heads

## 实现细节追踪

### 文件 1: `sharding_spreadsheets/module3/tpsp/group_query_attention_surrounding.csv`

```csv
行4: qkv 投影
     shape: "Batch/dp, (Seq/cp)/1, Dmodel/Head, (Head+2*KVHead)/tp"
     实际: [1, 1024, 64, 9]

行5: q = SLICE(qkv, dim=3, size=Head/tp)
     shape: [1, 1024, 64, 8]

行6: k = SLICE(qkv, dim=3, size=KVHead/tp)
     shape: [1, 1024, 64, 0.5]  # ← 小于 1!

行7: v = SLICE(qkv, dim=3, size=KVHead/tp)
     shape: [1, 1024, 64, 0.5]  # ← 小于 1!
```

**SLICE 操作的实现**:

文件: `symbolic_tensor_graph/ops/slice.py`

```python
@classmethod
def _eval_impl(cls, tensor):
    terms = tensor.op_attr.split(":")
    axis = int(terms[0])
    slice_size = sp.parse_expr(terms[1])  # 这里可以是符号表达式
    new_shape = copy.deepcopy(tensor.x1_shape)
    new_shape[axis] = slice_size  # 直接赋值，不检查是否 < 1
    
    num_ops = Tensor.eval_size(new_shape)
    return new_shape, tensor.x1_hidden, num_ops
```

**关键**: SLICE 操作不检查切分尺寸是否 < 1，允许符号表达式 `KVHead/tp = 0.5`。

### 文件 2: `sharding_spreadsheets/module3/tpsp/group_query_attention_kernel_fused.csv`

```csv
行3-4: k, v 输入
       shape: "Batch/dp, Seq/cp, Dmodel/Head, KVHead/tp"

行5: k2 = Broadcast(k, factor=Head/KVHead)
     op_type: I (Identical - 实际是特殊的操作)
     注释显示这是 Broadcast，广播因子 = Head/KVHead = 16

行7: qkv = CUSTOM(q, k2, v2)
     这里 q, k2, v2 的最后一维都是 Head/tp = 8
     可以正常进行 attention 计算
```

## 权重复制的实现位置

### 空间复制 - `graph_distributer.py`

当执行空间并行复制时：

```python
# symbolic_tensor_graph/graph/graph_distributer.py: 126-167
@classmethod
def _spatial_copy_graphs(cls, buckets, ..., spatial_parallel_dims, symbol_map_value):
    dim = spatial_parallel_dims[0]  # 假设是 tp
    
    for key in buckets.keys():
        for rank in range(symbol_map_value[dim]):  # rank = 0, 1, 2, ..., 7
            new_key = key + ((dim, rank),)
            new_buckets[new_key] = buckets[key]  # 所有 rank 共享同一个图
```

**关键**:
- 在优化模式下（`OPTIMIZED=1`），所有 TP ranks 共享同一个图（引用复制，不是深拷贝）
- 这意味着权重张量在内存中是共享的
- 对于 `KVHead/tp < 1` 的情况，自然实现了权重复制

### 通信匹配 - `coll_comm_matcher.py`

```python
# symbolic_tensor_graph/graph/coll_comm_matcher.py: 153-207
@classmethod
def get_parallel_dims(cls, shape, hidden, parallel_symbols):
    # 解析形状中的并行维度
    for dim in shape:
        for parallel_symbol in remaining_parallel_symbols:
            if parallel_symbol in dim.free_symbols:
                # dim 可以是 KVHead/tp，即使 < 1 也会被识别
                parallel_dims[matched] = cls.EndType.PARTITIONED, dim
```

**关键**:
- 通信匹配器只关心符号关系，不检查数值大小
- `KVHead/tp = 0.5` 仍然被视为 `PARTITIONED` 状态

## 数据流示例

### 前向传播（以 Rank 0 为例）

```
1. 权重加载
   wqkv[0]: [4096, 64, 9]
   ├─ Q 权重: [:, :, 0:8]   → 8 个 Q heads
   └─ KV 权重: [:, :, 8:9]  → 0.5 个 KV head (实际是 K[0], V[0])

2. QKV 投影
   x: [1, 1024, 4096]
   qkv = matmul(x, wqkv): [1, 1024, 64, 9]

3. 切分 QKV
   q = qkv[:, :, :, 0:8]:      [1, 1024, 64, 8]
   k = qkv[:, :, :, 8:8.5]:    [1, 1024, 64, 0.5]  # 符号维度
   v = qkv[:, :, :, 8.5:9]:    [1, 1024, 64, 0.5]

4. Broadcast K, V（在 kernel 内部）
   k2 = broadcast(k, 16):      [1, 1024, 64, 8]
   v2 = broadcast(v, 16):      [1, 1024, 64, 8]
   # 将 0.5 个 head 复制 16 次，得到 8 个 heads

5. Attention 计算
   attn = softmax(q @ k2.T) @ v2: [1, 1024, 64, 8]

6. 输出投影
   o = atmul(attn, wo):        [1, 1024, 4096]
   ├─ 需要 ALL_REDUCE 在 tp 维度
   └─ 聚合所有 8 个 ranks 的结果
```

### 反向传播（梯度流）

```
1. 输出梯度
   do: [1, 1024, 4096]
   ├─ ALL_REDUCE 后的完整梯度
   └─ 需要反向传播到 Q, K, V

2. Q 梯度
   dq: [1, 1024, 64, 8]  # 每个 rank 独立

3. K, V 梯度
   dk: [1, 1024, 64, 0.5]  # 符号维度
   dv: [1, 1024, 64, 0.5]
   
   ??  问题: 两个 rank 共享同一个 KV head
   
   解决方案: 需要 ALL_REDUCE 在共享 ranks 之间
   - Rank 0, 1 的 dK[0], dV[0] 需要 reduce
   - Rank 2, 3 的 dK[1], dV[1] 需要 reduce
   - ...

4. 权重梯度
   dwqkv: [4096, 64, 9]
   ├─ dQ 部分: [:, :, 0:8]   → 独立计算
   └─ dKV 部分: [:, :, 8:9]  → 需要跨 rank reduce
```

## 通信开销分析

### 前向传播通信

```
操作: o = matmul(attn, wo)
输入: attn[Batch, Seq/cp, Dmodel/Head, Head/tp] (PARTITIONED in tp)
输出: o[Batch, Seq/cp, Dmodel] (DUPLICATED)

通信: ALL_REDUCE 在 tp 维度
大小: Batch * Seq/cp * Dmodel = 1 * 1024 * 4096 = 4 MB (fp32)
```

### 反向传播通信

```
1. dwo 计算
   ALL_REDUCE 在 tp 维度
   大小: Dmodel/Head * Head/tp * Dmodel = 64 * 8 * 4096 ≈ 2 MB

2. dKV 梯度同步（可选）
   如果需要精确的梯度更新，可能需要额外的 reduce
   但在当前实现中，可能被优化掉了
```

## 与标准 MHA 的对比

| 特性 | MHA (Head=64) | GQA (Head=64, KVHead=4) |
|------|---------------|-------------------------|
| Q heads per rank (tp=8) | 64/8 = 8 | 64/8 = 8 |
| KV heads per rank | 64/8 = 8 | 4/8 = 0.5 |
| 权重复制 | 无 | 每 2 个 rank 共享 1 个 KV head |
| 前向通信 | ALL_REDUCE (tp) | ALL_REDUCE (tp) |
| 反向通信 | ALL_REDUCE (tp) | ALL_REDUCE (tp) + 可能的 KV reduce |
| 内存优势 | 基准 | KV cache 减少 16× |
| 计算开销 | 基准 | Broadcast 开销 (通常可忽略) |

## 为什么这是合理的？

### 1. 符号计算的灵活性

STG 使用 SymPy 进行符号推导，允许：
- `KVHead/tp = 4/8 = 1/2` 作为符号表达式存在
- 不在符号层面检查维度是否 < 1
- 依赖后端（ASTRA-sim 或真实硬件）处理实际分配

### 2. GQA 的本质

GQA 的核心思想就是：
- **K, V 使用更少的 heads**
- **通过 Broadcast 或 Repeat 机制，让少数 KV heads 服务多个 Q heads**

在 TP 场景下：
- `KVHead < tp` 是 GQA 在分布式环境的自然延伸
- 权重复制是实现的必然结果

### 3. 实际硬件支持

现代 GPU 框架（如 Megatron-LM）支持：
- 不均匀的张量切分
- 权重共享和复制
- 自动的 Broadcast 操作

## 验证方法

### 查看生成的通信组

```bash
python3 -m json.tool generated_attn_8npu/attention_tp8.json
```

输出（示例）:
```json
{
  "((pp, 0), (ep, 0), (cp, 0))": [1, 
    "((pp, 0), (ep, 0), (cp, 0), (tp, 0), (dp, 0))",
    "((pp, 0), (ep, 0), (cp, 0), (tp, 1), (dp, 0))",
    ...
    "((pp, 0), (ep, 0), (cp, 0), (tp, 7), (dp, 0))"
  ]
}
```

### 查看张量形状

在生成过程中，日志会显示：
```
transformer.0._sharded_weight: 
  [Dmodel**2/tp + Dmodel**2*(Head + 2*KVHead)/(Head*tp)] @ [1]
  = [4096**2/8 + 4096**2*72/(64*8)]
  = [2097152 + 294912]
  = 2392064 elements per rank
```

## 总结

### 核心机制

```
KVHead < tp 时的处理:

1. 符号层面
   - 允许 KVHead/tp < 1
   - 作为符号表达式保留

2. 图分发层面
   - 空间复制时，所有 TP ranks 共享同一个图
   - 权重张量自然被复制

3. 计算层面
   - 每 tp/KVHead 个 rank 共享 1 个 KV head 的权重
   - Broadcast 操作在 kernel 内部，将 KV heads 扩展到匹配 Q heads

4. 通信层面
   - 前向: ALL_REDUCE 聚合所有 TP ranks 的输出
   - 反向: ALL_REDUCE 同步梯度
```

### 关键文件

| 文件 | 作用 | 行数 |
|------|------|------|
| `sharding_spreadsheets/module3/tpsp/group_query_attention_surrounding.csv` | 定义 QKV 切分 | 行6-7 |
| `sharding_spreadsheets/module3/tpsp/group_query_attention_kernel_fused.csv` | 定义 Broadcast | 行5-6 |
| `symbolic_tensor_graph/ops/slice.py` | SLICE 操作（允许 < 1） | 行26-37 |
| `symbolic_tensor_graph/graph/graph_distributer.py` | 空间复制（权重共享） | 行126-167 |
| `symbolic_tensor_graph/graph/coll_comm_matcher.py` | 通信推断（符号匹配） | 行153-207 |

### 设计优势

? **灵活性**: 符号计算允许任意的并行配置
? **正确性**: 通过权重复制和 Broadcast，保证语义正确
? **高效性**: 优化模式下，减少不必要的深拷贝
? **通用性**: 同一套机制支持 MHA, MQA, GQA

### 注意事项

?? **权重冗余**: 当 `KVHead < tp` 时，每个 KV head 被复制到多个 ranks
?? **梯度同步**: 共享权重的 ranks 可能需要额外的梯度同步
?? **负载均衡**: 虽然 Q heads 均匀分配，但 KV heads 可能不均匀（在极端情况下）

---

## 相关文档

- [并行逻辑实现详解.md](./并行逻辑实现详解.md)
- [KVHead与TP关系分析.md](./KVHead与TP关系分析.md)
- [STG与ASTRAsim配合说明.md](./STG与ASTRAsim配合说明.md)

