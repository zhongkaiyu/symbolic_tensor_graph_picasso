# Group Query Attention Kernel 实现对比分析

## ? 两个文件的核心区别

### group_query_attention_kernel.csv (标准MHA版)
**位置**: `sharding_spreadsheets/module3/tpsp_moe/`

**特点**:
- ? **MHA (Multi-Head Attention)** 风格
- Q、K、V 都是相同的 head 数量
- 使用 `cp` (Context Parallel) 进行序列并行

```csv
行2: q,N,,,T,,"Batch/dp, Seq/cp, Dmodel/Head, Head/tp",1
行3: k,N,,,T,,"Batch/dp, Seq/cp, Dmodel/Head, Head/tp",1  ← 相同Head数
行4: v,N,,,T,,"Batch/dp, Seq/cp, Dmodel/Head, Head/tp",1  ← 相同Head数

行5: qk,N,q,k,M,"bsnh,bwnh->bswh",...  ← Q @ K^T
行6: qkv,N,qk,v,M,"bswh,bwnh->bsnh",... ← (Q@K^T) @ V
```

---

### group_query_attention_kernel_2.csv (GQA版本)
**位置**: `sharding_spreadsheets/module3/`

**特点**:
- ? **GQA (Group Query Attention)** - 现代实现
- K、V 使用更少的 head (KVHead < Head)
- 使用 `sp` (Sequence Parallel) 而不是 `cp`
- 需要 **Broadcast** 操作扩展 K/V

```csv
行2: q,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, Head/tp",1    ← Head个
行3: k,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, KVHead/tp",1  ← 只有KVHead个！
行4: v,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, KVHead/tp",1  ← 只有KVHead个！

行5: k2,N,k,,B,3*Head/KVHead,...  ← ? 关键：Broadcast扩展K
行6: v2,N,v,,B,3*Head/KVHead,...  ← ? 关键：Broadcast扩展V

行7: qk,N,q,k2,M,"bsnh,bwnh->bswh",...   ← Q @ K2^T (扩展后的K)
行8: qkv2,N,qk,v2,M,"bswh,bwnh->bsnh",... ← (Q@K^T) @ V2 (扩展后的V)
```

---

## ? 详细对比表

| 特性 | kernel.csv (MHA) | kernel_2.csv (GQA) |
|------|------------------|-------------------|
| **架构** | Multi-Head Attention | Group Query Attention |
| **Q Heads** | `Head/tp` | `Head/tp` |
| **K Heads** | `Head/tp` (全部) | `KVHead/tp` (部分) |
| **V Heads** | `Head/tp` (全部) | `KVHead/tp` (部分) |
| **序列并行** | `Seq/cp` (Context) | `Seq/sp` (Sequence) |
| **Broadcast** | ? 不需要 | ? 需要 (B操作) |
| **KV Cache大小** | 大 (Head个) | 小 (KVHead个，8倍减少) |
| **适用模型** | GPT-2, BERT | Llama3, Qwen3, Mistral |
| **Tensor数量** | 13个 | 18个 (多了k2,v2等) |

---

## ? 计算图实现逻辑

### MHA (kernel.csv) 流程

```
输入:
  q: [Batch/dp, Seq/cp, Dmodel/Head, Head/tp]
  k: [Batch/dp, Seq/cp, Dmodel/Head, Head/tp]    ← 64个head
  v: [Batch/dp, Seq/cp, Dmodel/Head, Head/tp]    ← 64个head

计算:
  qk = q @ k^T
    → [Batch/dp, Seq/cp, Seq, Head/tp]
    → einsum: "bsnh,bwnh->bswh"
  
  qkv = softmax(qk) @ v
    → [Batch/dp, Seq/cp, Dmodel/Head, Head/tp]
    → einsum: "bswh,bwnh->bsnh"

输出:
  qkv: [Batch/dp, Seq/cp, Dmodel/Head, Head/tp]
```

### GQA (kernel_2.csv) 流程

```
输入:
  q: [Batch/dp, Seq/sp, Dmodel/Head, Head/tp]     ← 64个head
  k: [Batch/dp, Seq/sp, Dmodel/Head, KVHead/tp]   ← 8个head (少8倍!)
  v: [Batch/dp, Seq/sp, Dmodel/Head, KVHead/tp]   ← 8个head (少8倍!)

Broadcast扩展:
  k2 = broadcast(k, factor=Head/KVHead)
    → [Batch/dp, Seq/sp, Dmodel/Head, Head/tp]    ← 扩展到64个head
    → op_type: B (Broadcast)
    → op_attr: "3*Head/KVHead"  (沿维度3广播)
  
  v2 = broadcast(v, factor=Head/KVHead)
    → [Batch/dp, Seq/sp, Dmodel/Head, Head/tp]    ← 扩展到64个head

计算:
  qk = q @ k2^T
    → [Batch/dp, Seq, Seq/sp, Head/tp]
    → 注意：Seq维度allgather (因为k的Seq/sp)
  
  qkv2 = softmax(qk) @ v2
    → [Batch/dp, Seq, Dmodel/Head, Head/tp]
  
  qkv = identity(qkv2)
    → [Batch/dp, Seq/sp, Dmodel/Head, Head/tp]
    → 重新分片到Seq/sp

输出:
  qkv: [Batch/dp, Seq/sp, Dmodel/Head, Head/tp]
```

---

## ? 如果要修改Kernel逻辑，从这些参数入手

### 1. **Shape维度（最重要）**

#### 修改并行策略
```csv
# 原始 (TP+SP)
q,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, Head/tp",1

# 改为只TP
q,N,,,T,,"Batch/dp, Seq, Dmodel/Head, Head/tp",1

# 改为TP+DP混合，无SP
q,N,,,T,,"Batch/dp, Seq, Dmodel/(dp*tp), Head/tp",1
```

#### 修改Head数量分配
```csv
# 原始GQA
k,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, KVHead/tp",1

# 改为不同的KVHead配置
k,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, KVHead/(2*tp)",1  # KVHead也TP切分

# 改回MHA
k,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, Head/tp",1  # K的head数=Q的head数
```

### 2. **Hidden维度（控制通信）**

```csv
# 原始 (hidden=1，完整数据)
q,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, Head/tp",1

# 改为部分reduce (hidden=1/tp)
q,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, Head/tp","1/tp"

# 这会导致:
# - 输入需要AllGather通信
# - 输出需要ReduceScatter通信
```

### 3. **Broadcast参数（GQA核心）**

```csv
# 原始
行5: k2,N,k,,B,3*Head/KVHead,...

# op_attr解析：
# - "3": 沿着第3个维度 (Head维度) broadcast
# - "*Head/KVHead": broadcast因子 (例如: 64/8=8倍)

# 修改broadcast维度
k2,N,k,,B,2*Head/KVHead,...  # 沿第2维度broadcast

# 修改broadcast因子（改变Q/KV比例）
k2,N,k,,B,3*Head/(KVHead*2),...  # 如果想要更多KVHead
```

### 4. **Einsum操作（计算模式）**

```csv
# 原始: Q @ K^T
qk,N,q,k,M,"bsnh,bwnh->bswh",...

# op_attr解析 (Einstein notation):
# - b: Batch维度
# - s: Seq维度 (Q的seq)
# - n: Head特征维度
# - h: Head数量
# - w: Seq维度 (K的seq)
# - ->: 输出
# - bswh: 输出shape [Batch, Seq_q, Seq_k, Head]

# 修改计算模式 (例如: 添加mask)
qk,N,q,k,M,"bsnh,bwnh,sw->bswh",...  # 添加mask输入 (需要同时修改x2)
```

### 5. **操作类型（计算逻辑）**

```csv
# 当前支持的操作类型:
# - T: PlaceHolder (输入)
# - M: Matmul (矩阵乘法)
# - B: Broadcast (广播)
# - I: Identical (恒等，可能触发通信)
# - A: Add (加法)
# - E: Element-wise (逐元素操作)
# - C: Concat (拼接)
# - SLICE: 切片
# - CUSTOM: 自定义融合操作

# 例如：改用CUSTOM融合QKV计算
qkv,N,q,,CUSTOM,"Batch*Seq*Dmodel*Head*3",...,"{\"data_deps\": [\"k\", \"v\"]}"
```

---

## ? 实际修改示例

### 示例1: 从GQA改回MHA

```csv
# 删除broadcast操作，直接使用k和v
# 将所有KVHead改为Head

# 修改前 (GQA):
k,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, KVHead/tp",1
k2,N,k,,B,3*Head/KVHead,...
qk,N,q,k2,M,"bsnh,bwnh->bswh",...

# 修改后 (MHA):
k,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, Head/tp",1
# 删除 k2 行
qk,N,q,k,M,"bsnh,bwnh->bswh",...  # 直接用k，不用k2
```

### 示例2: 修改并行策略（去掉SP）

```csv
# 修改前 (TP+SP):
q,N,,,T,,"Batch/dp, Seq/sp, Dmodel/Head, Head/tp",1
qk,N,q,k2,M,"bsnh,bwnh->bswh","Batch/dp, Seq, Dmodel/Head, Head/tp",1,"Batch/dp, Seq/sp, Dmodel/Head, Head/tp",1

# 修改后 (只TP):
q,N,,,T,,"Batch/dp, Seq, Dmodel/Head, Head/tp",1
qk,N,q,k2,M,"bsnh,bwnh->bswh","Batch/dp, Seq, Dmodel/Head, Head/tp",1,"Batch/dp, Seq, Dmodel/Head, Head/tp",1
```

### 示例3: 添加Flash Attention风格融合

```csv
# 创建一个融合的QKV计算节点
qkv,N,q,,CUSTOM,"Batch/dp*Seq/sp*Dmodel/Head*Head/tp*3","Batch/dp, Seq/sp, Dmodel/Head, Head/tp",1,"Batch/dp, Seq/sp, Dmodel/Head, Head/tp",1,,"{\"data_deps\": [\"k2\", \"v2\"]}"

# 这会创建一个单一的融合kernel，包含:
# - Q @ K^T
# - Softmax
# - @ V
# 减少memory I/O
```

---

## ? 关键参数详解

### CSV列含义

| 列名 | 含义 | 修改影响 |
|------|------|---------|
| `id` | Tensor名称 | 图中的节点标识 |
| `require_grads` | 是否需要梯度 | Y=训练, N=推理 |
| `x1, x2` | 输入tensor | 计算依赖关系 |
| `op_type` | 操作类型 | **核心：决定计算逻辑** |
| `op_attr` | 操作参数 | **核心：控制操作细节** |
| `x1_shape` | 输入1形状 | **核心：并行策略** |
| `x1_hidden` | 输入1 hidden | **核心：通信策略** |
| `x2_shape` | 输入2形状 | 双输入操作的第二个输入 |
| `x2_hidden` | 输入2 hidden | 双输入操作的通信 |
| `grad_of` | 梯度所属 | 反向传播连接 |
| `extra_attr` | 额外属性 | 如data_deps |

### 并行维度符号

```python
# Shape中的符号:
Batch/dp    # Batch被dp切分
Seq/cp      # Sequence被cp (context parallel) 切分
Seq/sp      # Sequence被sp (sequence parallel) 切分
Dmodel/tp   # Model dim被tp切分
Head/tp     # Head数量被tp切分
KVHead/tp   # KV Head数量被tp切分

# Hidden中的符号:
1           # 完整数据 (DUPLICATED)
1/tp        # 数据被tp切分 (PARTIALSUM)
1/(dp*sp)   # 数据被dp*sp切分
```

---

## ? 修改Checklist

如果你要修改kernel逻辑，按这个顺序检查：

```
? 1. 确定目标
   - [ ] 改变并行策略？(TP/DP/SP)
   - [ ] 改变attention类型？(MHA/GQA/MQA)
   - [ ] 优化性能？(融合操作)
   - [ ] 添加新功能？(mask, rope等)

? 2. 修改Shape
   - [ ] 输入tensor的shape (行2-4)
   - [ ] 中间计算的shape (行5-9)
   - [ ] 输出shape要匹配surrounding的期望

? 3. 修改Hidden
   - [ ] 通信策略是否需要调整？
   - [ ] 是否需要AllGather/ReduceScatter？

? 4. 修改操作
   - [ ] op_type是否正确？
   - [ ] op_attr参数是否匹配？
   - [ ] einsum notation是否正确？

? 5. 测试验证
   - [ ] 加载CSV无错误
   - [ ] Shape推断正确
   - [ ] 生成的通信正确
   - [ ] 运行模拟无错误
```

---

## ? 快速测试修改

```python
from symbolic_tensor_graph.graph.graph import TensorGraph

# 加载你修改的kernel
kernel = TensorGraph.load_tensor_graph("你的_kernel.csv")

# 检查
print(f"Tensors数量: {len(kernel.tensors)}")
for t in kernel.tensors:
    print(f"  {t.name}: shape={t.y_shape}, hidden={t.y_hidden}")

# 可视化
kernel.visualize("my_kernel", format="pdf")
```

---

## ? 总结

**核心区别：**
- `kernel.csv`: MHA，所有head数相同，简单直接
- `kernel_2.csv`: GQA，K/V head少，需要broadcast，省内存

**修改入口（按影响大小）：**
1. ? **Shape** (x1_shape, x2_shape) - 并行策略
2. ? **op_attr** - 计算细节（einsum, broadcast因子）
3. ? **Hidden** - 通信模式
4. ? **op_type** - 操作类型
5. ? **extra_attr** - 高级特性

**推荐修改顺序：**
1. 先改shape测试并行
2. 再改op_attr调整计算
3. 最后优化hidden减少通信

