# CSV计算图字段详解

## ? CSV表头完整列表

```csv
id, require_grads, x1, x2, op_type, op_attr, x1_shape, x1_hidden, x2_shape, x2_hidden, grad_of, extra_attr
```

---

## 1?? `id` - 张量唯一标识符

**含义**: 每个张量节点的唯一名称

**值类型**: 字符串

**示例**:
```
q              # Query张量
k              # Key张量  
v              # Value张量
qk             # Q@K的结果
wqkv           # QKV投影权重
dq             # Q的梯度
```

**命名规范**:
- 前向张量: `q`, `k`, `v`, `x`, `attn`, `o`
- 权重张量: `w` 开头，如 `wqkv`, `wo`, `wgate`
- 反向梯度: `d` 开头，如 `dq`, `dk`, `dv`, `dx`
- 中间结果: 描述性名称，如 `qk` (query@key), `qkv` (attention output)

**作用**:
- 在计算图中引用这个张量
- 通过 `x1`, `x2` 字段建立节点间的依赖关系

---

## 2?? `require_grads` - 是否需要梯度

**含义**: 该张量是否需要计算梯度（是否为可训练参数）

**值类型**: 单字符
- `Y` = Yes (需要梯度，通常是权重)
- `N` = No (不需要梯度，通常是激活值)

**示例**:
```csv
id     | require_grads | 说明
-------|---------------|------------------
wqkv   | Y             | QKV投影权重，需要训练
x      | N             | 输入激活值，不需要梯度
q      | N             | Query激活值，不需要梯度
dq     | N             | Q的梯度本身不需要梯度
```

**作用**:
- 标记哪些是模型参数（需要优化器更新）
- 影响梯度反向传播的计算
- FSDP等优化器会根据此标记处理参数分片

---

## 3?? `x1` - 第一个输入张量

**含义**: 当前操作的第一个输入张量的 `id`

**值类型**: 字符串（另一个张量的id）或空

**示例**:
```csv
id    | x1    | x2    | op_type | 操作说明
------|-------|-------|---------|------------------
q     |       |       | T       | 输入张量，无父节点
qk    | q     | k     | M       | qk = q @ k^T
qkv   | qk    | v     | M       | qkv = qk @ v
o     | o1    |       | I       | o = AllReduce(o1)
```

**特殊情况**:
- **空值**: 表示输入节点（无依赖），通常 `op_type=T`
- **单输入**: `x2` 为空，如 `SLICE`, `I` (Identical) 等一元操作
- **双输入**: 如矩阵乘法 `M`，需要 `x1` 和 `x2`

**作用**:
- 建立计算依赖关系
- 形成DAG（有向无环图）
- 决定计算的执行顺序

---

## 4?? `x2` - 第二个输入张量

**含义**: 当前操作的第二个输入张量的 `id`

**值类型**: 字符串或空

**示例**:
```csv
id    | x1    | x2    | op_type | 操作说明
------|-------|-------|---------|------------------
qk    | q     | k     | M       | 矩阵乘法，两个输入
o     | o1    |       | I       | AllReduce，单输入
q     | qkv   |       | SLICE   | 切片，单输入
```

**与 `x1` 的区别**:
- 矩阵乘法 `M`: `x1` 是左矩阵，`x2` 是右矩阵
- Einstein求和: 位置对应 `op_attr` 中的顺序

---

## 5?? `op_type` - 操作类型

**含义**: 该节点执行的计算操作类型

**值类型**: 单字符或短字符串

### 核心操作类型

| op_type | 全称 | 含义 | 示例 |
|---------|------|------|------|
| **T** | Tensor | 输入张量/占位符 | 输入 `x`, `wqkv` |
| **M** | Matmul | 矩阵乘法/Einstein求和 | `q @ k`, `x @ w` |
| **I** | Identical | 同步通信操作 | AllReduce, AllGather |
| **SLICE** | Slice | 张量切片 | 从 `qkv` 切出 `q` |
| **C** | Concat | 张量拼接 | KV cache拼接 |
| **B** | Broadcast | 广播扩展 | GQA中K/V扩展 |
| **ADD** | Addition | 逐元素相加 | Residual连接 |
| **RELU** | ReLU | 激活函数 | FFN激活 |
| **SOFTMAX** | Softmax | Softmax | Attention权重 |
| **LAYERNORM** | LayerNorm | 层归一化 | Transformer层 |

### 详细说明

#### **T (Tensor)** - 输入节点
```csv
id   | x1 | x2 | op_type | x1_shape                    | 说明
-----|----|----|---------|-----------------------------|---------
x    | -  | -  | T       | Batch/dp, Seq/cp, Dmodel/1  | 输入激活
wqkv | -  | -  | T       | Dmodel, Dmodel/Head, 3*Head/tp | 权重参数
```
- **无父节点**（`x1`, `x2` 为空）
- 表示计算图的起点
- 可以是激活值或权重

#### **M (Matmul)** - 矩阵乘法
```csv
id  | x1  | x2   | op_type | op_attr            | 说明
----|-----|------|---------|--------------------|-----------------
qkv | x   | wqkv | M       | bsm,mnh->bsnh      | x @ wqkv
qk  | q   | k    | M       | bsnh,bwnh->bswh    | q @ k^T
```
- **op_attr**: Einstein求和表达式
- 支持批量矩阵乘法
- 自动推断转置（通过einsum）

#### **I (Identical)** - 集合通信
```csv
id   | x1  | x2 | op_type | x1_hidden              | x2_hidden | 说明
-----|-----|----|---------|------------------------|-----------|------------
o    | o1  | -  | I       | ..., Dmodel/1          | -         | AllReduce
x00  | x0  | -  | I       | ..., (Seq/cp)/tp, ...  | -         | AllGather
```
- 对比 `x1_hidden` 和当前 `x1_hidden`，自动推断通信类型
- **变化模式** → **通信类型**:
  - `Dmodel/1` → `Dmodel` : AllGather
  - `Dmodel` → `Dmodel/1` : ReduceScatter  
  - 形状不变但需要同步: AllReduce

#### **SLICE** - 张量切片
```csv
id | x1  | x2 | op_type | op_attr      | 说明
---|-----|----|---------|--------------|------------------
q  | qkv | -  | SLICE   | 3:Head/tp    | 从qkv第3维切出Head/tp个
k  | qkv | -  | SLICE   | 3:Head/tp    | 同上
v  | qkv | -  | SLICE   | 3:Head/tp    | 同上
```
- **op_attr 格式**: `维度索引:切片大小`
- 用于 QKV分离、专家分离等

#### **C (Concat)** - 张量拼接
```csv
id        | x1      | x2    | op_type | op_attr | 说明
----------|---------|-------|---------|---------|------------------
k_new     | k_cache | k     | C       | 1       | 沿维度1(Seq)拼接
dqkv      | dkv     | dq    | SLICE   | 3:3*Head/tp | 反向时也可用SLICE
```
- **op_attr**: 拼接的维度索引
- 常用于 KV cache、梯度拼接

#### **B (Broadcast)** - 广播扩展
```csv
id | x1 | x2 | op_type | op_attr       | 说明
---|----|----|---------|---------------|------------------
k2 | k  | -  | B       | 3*Head/KVHead | 将K从KVHead扩展到Head
```
- **op_attr**: 扩展因子
- 用于 GQA (Group Query Attention)

---

## 6?? `op_attr` - 操作属性

**含义**: 操作的具体参数，根据 `op_type` 不同而不同

**值类型**: 字符串，格式取决于操作类型

### 按操作类型的 op_attr 格式

#### 1. **Matmul (M)** - Einstein求和表达式
```
格式: "输入1维度,输入2维度->输出维度"
示例:
  bsm,mnh->bsnh     # x @ wqkv
  bsnh,bwnh->bswh   # q @ k^T (注意k的w维度)
  bswh,bwnh->bsnh   # qk @ v
```
**字母含义**:
- `b`: Batch
- `s`: Seq (source)
- `w`: Seq (key/value, width)
- `m`: Dmodel (model dimension)
- `n`: Dmodel_output
- `h`: Head

#### 2. **SLICE** - 切片参数
```
格式: "维度:大小"
示例:
  3:Head/tp         # 第3维切出Head/tp个元素
  3:2*Head/tp       # 第3维切出2*Head/tp个元素
```

#### 3. **Concat (C)** - 拼接维度
```
格式: "维度索引"
示例:
  1                 # 沿第1维(Seq)拼接
  3                 # 沿第3维拼接
```

#### 4. **Broadcast (B)** - 扩展因子
```
格式: "表达式"
示例:
  3*Head/KVHead     # 扩展到3倍
  Head/KVHead       # 扩展到Head/KVHead倍
```

#### 5. **其他操作**
```
ADD, RELU, SOFTMAX 等通常不需要 op_attr（为空）
```

---

## 7?? `x1_shape` - 第一个输入的形状

**含义**: `x1` 张量的符号化形状

**值类型**: 逗号分隔的维度表达式

**格式**:
```
Dim0/parallel0, Dim1/parallel1, Dim2/parallel2, ...
```

**示例**:
```csv
x1_shape 示例                          | 说明
---------------------------------------|------------------
Batch/dp, Seq/cp, Dmodel               | 3D张量，Batch按dp切，Seq按cp切
Dmodel, Dmodel/Head, Head/tp           | 权重，最后一维按tp切
Batch/dp, Seq, Dmodel/Head, Head/tp    | 4D张量，混合切分
```

### 符号化维度

| 符号 | 含义 | 示例值 |
|------|------|--------|
| **Batch** | 批量大小 | 32 |
| **Seq** | 序列长度 | 1024 |
| **Dmodel** | 模型维度 | 4096 |
| **Dff** | FFN维度 | 16384 |
| **Head** | 注意力头数 | 32 |
| **KVHead** | KV头数(GQA) | 8 |
| **Dmodel/Head** | 每个头的维度 | 128 |

### 并行切分标记

| 标记 | 含义 | 示例 |
|------|------|------|
| `/dp` | 按Data Parallel切分 | `Batch/dp` |
| `/tp` | 按Tensor Parallel切分 | `Head/tp` |
| `/cp` | 按Context Parallel切分 | `Seq/cp` |
| `/sp` | 按Sequence Parallel切分 | `Seq/sp` |
| `/(dp*tp)` | 按dp和tp的乘积切分 | `Dmodel/(dp*tp)` |
| `/1` | 不切分，全部保留 | `Dmodel/1` |

**嵌套切分示例**:
```csv
(Seq/cp)/tp     # 先按cp切Seq，再按tp切结果
```

---

## 8?? `x1_hidden` - 第一个输入的隐藏维度系数

**含义**: 用于通信推断的"完整度"系数

**值类型**: 浮点数（通常是 `1` 或 `1/N`）

**核心作用**: 
- 配合 `x1_shape` 中的切分标记，判断张量是否完整
- 推断需要的集合通信类型

### 理解 `hidden` 系数

```
hidden = 1      → 张量是完整的
hidden = 1/2    → 张量只有一半
hidden = 1/tp   → 张量按tp切分，每个rank只有1/tp
hidden = 1/(dp*tp) → 张量按dp和tp切分
```

### 通信推断逻辑

比较 **输入hidden** 和 **输出hidden**:

```python
if 输入_hidden < 输出_hidden:
    # 从不完整到完整 → AllGather
    # 例: 1/tp → 1
    
if 输入_hidden > 输出_hidden:
    # 从完整到不完整 → ReduceScatter
    # 例: 1 → 1/tp
    
if 输入_hidden == 输出_hidden 但需要同步:
    # AllReduce
```

### 实际示例

#### AllGather示例
```csv
id  | x1 | op_type | x1_shape                | x1_hidden | 本节点hidden | 通信类型
----|----|---------|-----------------------  |-----------|-------------|----------
o   | o1 | I       | ..., Dmodel/1           | 1         | 1           | AllGather
```
**解释**: 
- `o1` 的 `Dmodel/1` 表示已经切分
- `x1_hidden=1` 但 `shape` 中有 `/1` 说明需要gather
- 输出hidden也是1，表示完整

#### ReduceScatter示例
```csv
id   | x1 | op_type | x1_shape           | x1_hidden | 本节点hidden | 通信类型
-----|----|---------|-------------------|-----------|-------------|----------
xdown| x  | I       | Batch/dp, Seq/cp, Dmodel | 1      | 1/(cp)      | ReduceScatter
```

#### AllReduce示例（TP通信）
```csv
# TP并行后，局部结果需要AllReduce求和
id | x1  | op_type | x1_hidden | 本节点hidden | 通信
---|-----|---------|-----------|-------------|-------
o  | o1  | I       | 1         | 1           | AllReduce
```

---

## 9?? `x2_shape` - 第二个输入的形状

**含义**: `x2` 张量的符号化形状

**格式**: 同 `x1_shape`

**示例**:
```csv
id  | x1 | x2   | x1_shape              | x2_shape                   | op
----|----| -----|----------------------|---------------------------|---------
qkv | x  | wqkv | Batch/dp, Seq, Dmodel| Dmodel, Dmodel/Head, 3*Head/tp | M
```

**作用**:
- 用于形状推断和验证
- 检查矩阵乘法维度是否匹配
- 推断输出形状

---

## ? `x2_hidden` - 第二个输入的隐藏维度系数

**含义**: `x2` 的"完整度"系数

**值类型**: 同 `x1_hidden`

**示例**:
```csv
id  | x1_hidden | x2_hidden | 说明
----|-----------|-----------|------------------
qkv | 1         | 1         | 两个输入都是完整的
```

---

## 1??1?? `grad_of` - 梯度对应的前向张量

**含义**: 如果当前张量是梯度，指明它是哪个前向张量的梯度

**值类型**: 字符串（前向张量的id）或空

**示例**:
```csv
id    | grad_of | 说明
------|---------|------------------
dq    | q       | dq是q的梯度
dk    | k       | dk是k的梯度
dv    | v       | dv是v的梯度
dwqkv | wqkv    | dwqkv是wqkv的梯度
do    | o       | do是o的梯度
q     |         | q不是梯度，为空
```

**作用**:
- 建立前向-反向的对应关系
- 用于自动微分和梯度累积
- FSDP等优化器根据此字段处理参数梯度

**特殊情况**:
```csv
id   | grad_of | require_grads | 说明
-----|---------|---------------|------------------
dwo  | wo      | N             | 权重梯度本身不需要二阶梯度
do1  | o1      | N             | 中间梯度
```

---

## 1??2?? `extra_attr` - 额外属性

**含义**: 扩展字段，用于特殊操作或调试信息

**值类型**: JSON字符串或键值对

**示例**:
```csv
extra_attr 示例                | 说明
-------------------------------|------------------
{"dropout": 0.1}               | Dropout概率
{"rope": true}                 | 使用RoPE位置编码
{"flash_attn": true}           | 使用Flash Attention
{"checkpoint": true}           | 激活检查点
```

**常见用途**:
- Dropout参数
- 位置编码类型 (RoPE, ALiBi)
- 优化标记 (Flash Attention, Fused Kernels)
- 调试信息

**注意**: 
- 通常为空
- 解析逻辑在 `convert_chakra.py` 中处理
- 不影响基本的形状推断和通信匹配

---

## ? 完整示例解析

让我们看一个完整的attention例子：

```csv
id  | require_grads | x1 | x2   | op_type | op_attr        | x1_shape              | x1_hidden | x2_shape              | x2_hidden | grad_of | extra_attr
----|---------------|----| -----|---------|----------------|-----------------------|-----------|-----------------------|-----------|---------|------------
x   | N             |    |      | T       |                | Batch/dp, Seq/cp, Dmodel/1 | 1    |                       |           |         |
wqkv| Y             |    |      | T       |                | Dmodel, Dmodel/Head, 3*Head/tp | 1 |                    |           |         |
qkv | N             | x  | wqkv | M       | bsm,mnh->bsnh  | Batch/dp, Seq/cp, Dmodel | 1     | Dmodel, Dmodel/Head, 3*Head/tp | 1 |         |
q   | N             | qkv|      | SLICE   | 3:Head/tp      | Batch/dp, Seq/cp, Dmodel/Head, 3*Head/tp | 1 |            |           |         |
k   | N             | qkv|      | SLICE   | 3:Head/tp      | Batch/dp, Seq/cp, Dmodel/Head, 3*Head/tp | 1 |            |           |         |
qk  | N             | q  | k    | M       | bsnh,bwnh->bswh| Batch/dp, Seq, Dmodel/Head, Head/tp | 1 | Batch/dp, Seq/cp, Dmodel/Head, Head/tp | 1 | |
```

### 逐行解析

**行1: 输入 `x`**
- `require_grads=N`: 激活值，不是参数
- `x1, x2` 为空: 输入节点
- `op_type=T`: Tensor占位符
- `x1_shape`: 3D张量，Batch按dp切，Seq按cp切，Dmodel不切
- `x1_hidden=1`: 完整张量

**行2: 权重 `wqkv`**
- `require_grads=Y`: 可训练参数
- `op_type=T`: 权重占位符
- `x1_shape`: QKV投影权重，最后一维(Head)按tp切分
- 输出维度 `3*Head/tp` 表示Q、K、V三份

**行3: QKV投影 `qkv`**
- `x1=x, x2=wqkv`: 输入和权重
- `op_type=M`: 矩阵乘法
- `op_attr=bsm,mnh->bsnh`: Einstein求和
  - `x` 是 `(b,s,m)` 
  - `wqkv` 是 `(m,n,h)` 
  - 输出是 `(b,s,n,h)`
- 维度对应:
  - `b` → `Batch/dp`
  - `s` → `Seq/cp`
  - `m` → `Dmodel`
  - `n` → `Dmodel/Head`
  - `h` → `3*Head/tp` (QKV三份)

**行4-5: 切片 `q`, `k`**
- `x1=qkv`: 从qkv切出
- `op_type=SLICE`: 切片操作
- `op_attr=3:Head/tp`: 在第3维切出 `Head/tp` 个元素
- 每次切片提取QKV中的一份

**行6: Attention Score `qk`**
- `x1=q, x2=k`: Query和Key
- `op_type=M`: 矩阵乘法
- `op_attr=bsnh,bwnh->bswh`: 
  - `q` 是 `(b,s,n,h)` (query position)
  - `k` 是 `(b,w,n,h)` (key position)
  - 输出 `(b,s,w,h)` (attention scores)
- 注意 `k` 使用 `w` (width) 表示key的序列维度

---

## ? 字段关系总结

```
计算图结构:
  id ─┬─ x1 ───→ 建立依赖关系
      └─ x2 ───→ (DAG边)

操作定义:
  op_type ──→ 操作类型
  op_attr ──→ 操作参数

形状系统:
  x1_shape ──┬─→ 符号化形状
  x2_shape ──┤   (维度表达式)
  x1_hidden ─┼─→ 完整度系数
  x2_hidden ─┴   (通信推断)

梯度系统:
  require_grads ──→ 是否为参数
  grad_of ────────→ 梯度对应关系

扩展:
  extra_attr ─────→ 额外配置
```

---

## ? 修改参数指南

### 要改变并行策略

**修改**: `x1_shape`, `x2_shape` 中的切分标记
```csv
# 从TP改为DP
Head/tp  →  Head/dp

# 混合并行
Dmodel/(dp*tp)

# 不切分
Dmodel/1
```

### 要改变计算逻辑

**修改**: `op_type`, `op_attr`
```csv
# 改变矩阵乘法方式
op_attr: "bsm,mn->bsn"  →  "bsm,nm->bsn"  (转置)

# 改变切片维度
op_attr: "3:Head/tp"  →  "2:Head/tp"  (不同维度)
```

### 要改变通信模式

**修改**: `x1_hidden`, 以及 `x1_shape` 中的切分
```csv
# 从AllReduce改为AllGather
x1_shape: "Dmodel/tp"  +  x1_hidden: 1/(tp)
→
x1_shape: "Dmodel"  +  x1_hidden: 1

# Identical节点 (op_type=I) 会自动推断通信类型
```

### 要改变模型结构

**修改**: `x1`, `x2` 依赖关系，以及 `x1_shape`
```csv
# 添加residual连接
增加节点: out, N, x, attn, ADD, ...

# 改变head数量
Head/tp  →  2*Head/tp  (所有相关行)
```

---

## ? 检查清单

修改CSV后，检查以下内容：

```
? 1. ID唯一性
   - [ ] 所有id不重复
   - [ ] 梯度id以'd'开头

? 2. 依赖关系
   - [ ] x1/x2引用的id存在
   - [ ] 无循环依赖
   - [ ] 输入节点(op_type=T)的x1/x2为空

? 3. 形状一致性
   - [ ] 矩阵乘法维度匹配
   - [ ] einsum表达式正确
   - [ ] 切片维度合法

? 4. 并行标记
   - [ ] 所有维度都有切分标记 (/dp, /tp, /1)
   - [ ] hidden值与切分一致
   - [ ] 通信节点(op_type=I)前后hidden变化正确

? 5. 梯度对应
   - [ ] grad_of指向存在的前向节点
   - [ ] 权重节点的require_grads=Y
   - [ ] 梯度节点的require_grads=N
```

---

## ? 快速测试

创建测试脚本验证CSV:

```python
from symbolic_tensor_graph.graph import TensorGraph

# 加载CSV
graph = TensorGraph.load_tensor_graph("your_file.csv")

# 检查节点数
print(f"节点数: {len(graph.tensors)}")

# 检查依赖
for t in graph.tensors:
    print(f"{t.id}: x1={t.x1.id if t.x1 else None}, "
          f"x2={t.x2.id if t.x2 else None}, "
          f"op={t.op_type}")

# 检查形状
for t in graph.tensors:
    print(f"{t.id}: shape={t.shape}, hidden={t.hidden}")
```

---

## ? 相关文件

- **图加载**: `symbolic_tensor_graph/graph/graph.py`
- **通信匹配**: `symbolic_tensor_graph/graph/coll_comm_matcher.py`
- **图分发**: `symbolic_tensor_graph/graph/graph_distributer.py`
- **转换Chakra**: `symbolic_tensor_graph/graph/convert_chakra.py`

---

**最后更新**: 2025-12-28

