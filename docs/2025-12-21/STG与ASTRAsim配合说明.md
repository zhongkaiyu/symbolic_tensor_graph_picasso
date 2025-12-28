# STG 与 ASTRA-sim 的配合：拓扑结构的使用方式

## 核心理解：职责分离

您的理解需要一个重要修正：

**? 错误理解**：
> 物理拓扑+逻辑拓扑应该要被 symbolic_tensor_graph 这个程序调用才能正常测试

**? 正确理解**：
> - **STG (symbolic_tensor_graph)**：负责生成工作负载（Chakra traces）+ 逻辑通信组
> - **ASTRA-sim**：负责模拟执行，需要物理拓扑配置 + STG 生成的工作负载

## 完整的工作流程

```
┌──────────────────────────────────────────────────────────────────┐
│ 第一步：STG 生成工作负载                                            │
│                                                                    │
│ python main.py --output_dir generated_attn_8npu/ \                │
│     --output_name attention_tp8 \                                  │
│     --model_type moe_attention \                                   │
│     --tp 8 --num_stacks 1 --batch 1 --seq 1024                    │
│                                                                    │
│ 输出：                                                              │
│   ├─ attention_tp8.0.et    (GPU 0 的计算+通信追踪)                 │
│   ├─ attention_tp8.1.et    (GPU 1 的计算+通信追踪)                 │
│   ├─ ...                                                           │
│   ├─ attention_tp8.7.et    (GPU 7 的计算+通信追踪)                 │
│   └─ attention_tp8.json    (逻辑通信组信息)                         │
│                                                                    │
│ ★ STG 不关心物理拓扑！只定义逻辑并行和通信模式                       │
└──────────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────────┐
│ 第二步：准备 ASTRA-sim 的拓扑配置文件（人工准备）                    │
│                                                                    │
│ 需要三类配置文件：                                                  │
│   1. system.txt     - 计算性能（roofline 模型）                    │
│   2. network.json   - 物理网络拓扑                                  │
│   3. memory.json    - 远程内存配置                                  │
│                                                                    │
│ ★ 这些文件由用户根据目标硬件手动编写                                 │
└──────────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────────┐
│ 第三步：ASTRA-sim 运行模拟                                          │
│                                                                    │
│ AnalyticalAstra \                                                  │
│     --workload-configuration=generated_attn_8npu/attention_tp8 \   │
│     --system-configuration=system/sample_a100.txt \                │
│     --network-configuration=network/dgx_a100.json \                │
│     --remote-memory-configuration=memory/no_expansion.json         │
│                                                                    │
│ ★ ASTRA-sim 读取 STG 的输出 + 物理拓扑配置 → 模拟执行               │
└──────────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────────┐
│ 第四步：ASTRA-sim 输出模拟结果                                      │
│                                                                    │
│ 输出：                                                              │
│   - 总执行周期数                                                    │
│   - 每个 NPU 的时间统计                                             │
│   - 通信时间 vs 计算时间                                            │
│   - 网络拥塞情况                                                    │
│   - 等等...                                                        │
└──────────────────────────────────────────────────────────────────┘
```

## 详细解释

### 1. STG 的职责：生成逻辑工作负载

#### 1.1 生成的 `.et` 文件内容

每个 `.et` 文件（Chakra Execution Trace）包含：

```protobuf
# attention_tp8.0.et (GPU 0 的追踪)

Node 1:
  type: COMP_NODE
  name: "transformer.0.mha.q"
  id: 1
  num_ops: 536870912       # FLOPs (计算量)
  tensor_size: 2097152     # 内存大小 (bytes)
  data_deps: []

Node 2:
  type: COLL_COMM_NODE
  name: "transformer.0.mha.attn_X1_COMM"
  id: 2
  comm_type: ALL_REDUCE    # 通信类型
  comm_size: 2097152       # 通信数据量 (bytes)
  comm_group: 1            # 逻辑通信组 ID
  data_deps: [1]

Node 3:
  type: COMP_NODE
  name: "transformer.0.mha.wo"
  id: 3
  num_ops: 268435456
  tensor_size: 1048576
  data_deps: [2]

# ... 更多节点
```

**关键点**：
- ? 包含计算节点（COMP_NODE）
- ? 包含集合通信节点（COLL_COMM_NODE）
- ? 包含点对点通信节点（SEND/RECV）
- ? 包含依赖关系（data_deps）
- ? **不包含**物理拓扑信息（如哪个 GPU 连接到哪个交换机）
- ? **不包含**网络带宽、延迟等参数

#### 1.2 生成的 `.json` 文件内容

```json
// attention_tp8.json
{
  "1": [0, 1, 2, 3, 4, 5, 6, 7],   // 通信组 1: 所有 8 个 GPU (TP 组)
  "2": [0, 1],                      // 通信组 2: GPU 0-1 (PP 组，如果有)
  "3": [2, 3],                      // 通信组 3: GPU 2-3
  // ...
}
```

**含义**：
- 定义了**逻辑通信组**：哪些 GPU 需要一起通信
- 例如 `comm_group: 1` 对应的 GPU 列表是 `[0, 1, 2, 3, 4, 5, 6, 7]`
- 这是**逻辑层面**的信息，不涉及物理连接

### 2. ASTRA-sim 的职责：物理模拟

#### 2.1 需要的三类配置文件

**A. System Configuration (`system.txt`)**

定义计算性能（Roofline 模型）：

```txt
# sample_a100.txt
scheduling-policy: LIFO
endpoint-delay: 1
active-chunks-per-dimension: 1

# Compute performance (simplified roofline)
[
  {FP64, 9700000000000},     # 9.7 TFLOPS FP64
  {FP32, 19500000000000},    # 19.5 TFLOPS FP32
  {FP16, 312000000000000},   # 312 TFLOPS FP16 (Tensor Core)
  {INT8, 624000000000000}    # 624 TOPS INT8
]

memory-bandwidth: 1555000000000   # 1555 GB/s HBM2e
```

**B. Network Configuration (`network.json`)**

定义**物理网络拓扑**：

```json
// dgx_a100.json (8-GPU DGX A100)
{
  "topology-name": "Switch",
  "topologies-per-dim": [1],
  "dimensions-count": 1,
  "units-count": [8],           // 8 个 GPU
  
  "links-count": [1],           // 每个 GPU 有 1 条链路到交换机
  "link-latency": [500],        // 链路延迟 500ns
  "link-bandwidth": [300],      // NVLink 带宽 300 GB/s
  
  "nic-latency": [500],
  "router-latency": [500],
  
  "routing": "shortest-path"
}
```

更复杂的例子（2D Torus）：

```json
// torus_2d_4x4.json (16 GPU 的 2D Torus)
{
  "topology-name": "Torus2D",
  "topologies-per-dim": [1, 1],
  "dimensions-count": 2,
  "units-count": [4, 4],         // 4×4 网格
  
  "links-count": [2, 2],         // 每个维度 2 条链路
  "link-latency": [1000, 1000],
  "link-bandwidth": [100, 100],  // 100 GB/s per link
  
  "routing": "dimension-order"
}
```

**C. Memory Configuration (`memory.json`)**

```json
// no_memory_expansion.json
{
  "num-npus": 8,
  "memory-expansion": false
}
```

#### 2.2 ASTRA-sim 如何使用这些文件

```python
# eg_simulator/executor/astrasim_executor.py (第 90-108 行)

def run(self):
    # 构建命令
    cmd = f"{self.astrasim_bin} \
            --workload-configuration={self.workload} \      # STG 生成的 .et 文件
            --system-configuration={self.system} \          # 计算性能
            --network-configuration={self.network} \        # 物理拓扑
            --remote-memory-configuration={self.memory}"    # 内存配置
    
    # 运行 ASTRA-sim
    pipe_out = os.popen(cmd, "r")
    lines = pipe_out.readlines()
    
    # 解析输出（提取总周期数）
    cycles = -1
    for line in reversed(lines):
        if "sys[" in line:
            cycles = int(line[...])  # 提取周期数
            break
    
    return cycles
```

**ASTRA-sim 内部处理**：

1. **读取工作负载** (`.et` 文件)
   ```
   解析每个 GPU 的计算节点和通信节点
   建立依赖图
   ```

2. **读取通信组** (`.json` 文件)
   ```
   comm_group 1 → [GPU 0, 1, 2, 3, 4, 5, 6, 7]
   comm_group 2 → [GPU 0, 1]
   ...
   ```

3. **映射到物理拓扑** (`network.json`)
   ```
   逻辑 GPU 0 → 物理节点 0 → 交换机端口 0
   逻辑 GPU 1 → 物理节点 1 → 交换机端口 1
   ...
   
   计算通信路径：
   - ALL_REDUCE on comm_group 1:
     * GPU 0 → Switch → 广播到所有 7 个其他 GPU
     * 使用 Ring AllReduce 算法
     * 每条链路传输 comm_size/8 数据
     * 考虑链路带宽 300 GB/s
     * 考虑链路延迟 500 ns
     * 计算总时间 = (数据量/带宽) + 延迟
   ```

4. **模拟执行**
   ```
   按照依赖关系调度节点：
   - Node 1 (COMP): 根据 num_ops 和 system.txt 计算时间
     * 时间 = num_ops / peak_flops
   - Node 2 (COMM): 根据 comm_size 和 network.json 计算时间
     * 时间 = (comm_size/bandwidth) + latency
     * 考虑网络拥塞
   - 继续执行 Node 3, 4, ...
   
   跟踪每个 GPU 的时间轴
   输出总周期数和统计信息
   ```

### 3. 逻辑拓扑 vs 物理拓扑

#### 3.1 逻辑拓扑（STG 定义）

```python
# STG 生成的通信组（逻辑）
# TP=8 的情况

comm_group_1 = {
    "type": "ALL_REDUCE",
    "participants": [0, 1, 2, 3, 4, 5, 6, 7],  # 逻辑 GPU ID
    "dimension": "tp"                          # 张量并行维度
}
```

**含义**：
- 这是**算法层面**的要求
- "这 8 个 GPU 需要一起做 ALL_REDUCE"
- 不关心它们如何物理连接

#### 3.2 物理拓扑（ASTRA-sim 配置）

```json
// 示例 1: 全连接交换机（DGX A100）
{
  "topology-name": "Switch",
  "units-count": [8],
  "link-bandwidth": [300]    // 每个 GPU 到交换机 300 GB/s
}

物理连接：
GPU 0 ──300GB/s──┐
GPU 1 ──300GB/s──┤
GPU 2 ──300GB/s──┤
GPU 3 ──300GB/s──├─ 交换机
GPU 4 ──300GB/s──┤
GPU 5 ──300GB/s──┤
GPU 6 ──300GB/s──┤
GPU 7 ──300GB/s──┘

特点：任意两个 GPU 之间只需 1 跳
```

```json
// 示例 2: 2D Torus (较慢的互连)
{
  "topology-name": "Torus2D",
  "units-count": [4, 4],
  "link-bandwidth": [100]    // 每条链路 100 GB/s
}

物理连接 (4×4 网格):
0 ─ 1 ─ 2 ─ 3
│   │   │   │
4 ─ 5 ─ 6 ─ 7
│   │   │   │
8 ─ 9 ─ 10─ 11
│   │   │   │
12─ 13─ 14─ 15

特点：GPU 0 到 GPU 15 需要 6 跳（更慢）
```

#### 3.3 ASTRA-sim 如何映射

```
逻辑 ALL_REDUCE (comm_group_1: [0,1,2,3,4,5,6,7])
    +
物理拓扑 (Switch)
    ↓
模拟过程：
1. 选择 AllReduce 算法（Ring / Tree / ...）
2. 根据物理拓扑计算每一步的通信时间
3. 累加得到总时间

示例（Ring AllReduce on Switch）：
Step 1: GPU 0→1, 1→2, ..., 7→0  (parallel, 1-hop each)
  时间 = (chunk_size / 300GB/s) + 500ns
Step 2: GPU 0→1, 1→2, ..., 7→0  (again)
  时间 = (chunk_size / 300GB/s) + 500ns
...
总共 2*(N-1) 步，N=8
```

## 实际使用示例

### 场景 1: 评估不同拓扑的影响

```bash
# 步骤 1: 用 STG 生成工作负载（只需一次）
python main.py --output_dir workload/ --output_name attn_tp8 \
    --model_type moe_attention --tp 8 --num_stacks 1

# 步骤 2: 在不同拓扑上运行（ASTRA-sim）

# 2a. DGX A100 (NVLink Switch)
AnalyticalAstra \
    --workload-configuration=workload/attn_tp8 \
    --system-configuration=configs/a100.txt \
    --network-configuration=configs/dgx_nvlink.json \
    --remote-memory-configuration=configs/no_mem.json
# 输出: 1000000 cycles

# 2b. 以太网连接
AnalyticalAstra \
    --workload-configuration=workload/attn_tp8 \
    --system-configuration=configs/a100.txt \
    --network-configuration=configs/ethernet_100g.json \
    --remote-memory-configuration=configs/no_mem.json
# 输出: 5000000 cycles (5倍慢！)

# 2c. 2D Torus
AnalyticalAstra \
    --workload-configuration=workload/attn_tp8 \
    --system-configuration=configs/a100.txt \
    --network-configuration=configs/torus_2d.json \
    --remote-memory-configuration=configs/no_mem.json
# 输出: 3000000 cycles
```

**结论**：
- 同一个工作负载（STG 生成）
- 在不同物理拓扑上性能差异巨大
- 帮助你选择合适的硬件配置

### 场景 2: 评估不同并行策略

```bash
# 生成不同的并行策略
python main.py --output_dir workload/ --output_name tp8 \
    --tp 8 --dp 1  # 纯 TP

python main.py --output_dir workload/ --output_name dp8 \
    --tp 1 --dp 8  # 纯 DP

python main.py --output_dir workload/ --output_name tp4_dp2 \
    --tp 4 --dp 2  # 混合

# 在同一拓扑上比较
for workload in tp8 dp8 tp4_dp2; do
    AnalyticalAstra \
        --workload-configuration=workload/$workload \
        --system-configuration=configs/a100.txt \
        --network-configuration=configs/dgx_nvlink.json \
        --remote-memory-configuration=configs/no_mem.json
done

# 比较哪种策略更快
```

## comm_group.json 的作用

### STG 生成的格式

```json
// attention_tp8.json
{
  "1": [0, 1, 2, 3, 4, 5, 6, 7]   // TP 通信组
}
```

### ASTRA-sim 如何使用

```cpp
// ASTRA-sim 内部（伪代码）

// 1. 读取通信组
comm_groups = load_json("attention_tp8.json");
// comm_groups[1] = [0, 1, 2, 3, 4, 5, 6, 7]

// 2. 读取 Chakra 节点
for each node in traces:
    if node.type == COLL_COMM_NODE:
        group_id = node.comm_group;      // 1
        participants = comm_groups[group_id];  // [0,1,2,3,4,5,6,7]
        
        // 3. 映射到物理拓扑
        physical_nodes = [];
        for logical_id in participants:
            physical_node = topology.get_node(logical_id);
            physical_nodes.append(physical_node);
        
        // 4. 选择集合通信算法
        if node.comm_type == ALL_REDUCE:
            algorithm = select_allreduce_algo(topology, physical_nodes);
            // 可能选择 Ring, Tree, Butterfly 等
        
        // 5. 模拟执行
        time = simulate_collective(algorithm, physical_nodes, node.comm_size);
        
        // 6. 更新时间轴
        for pnode in physical_nodes:
            pnode.current_time += time;
```

## 总结

### ? 正确的理解

1. **STG 的职责**：
   - 生成工作负载追踪（计算 + 逻辑通信）
   - 定义逻辑通信组（哪些 GPU 需要通信）
   - **不关心物理拓扑**

2. **ASTRA-sim 的职责**：
   - 读取 STG 生成的工作负载
   - 读取用户提供的物理拓扑配置
   - 模拟执行，输出性能指标
   - **负责物理层面的映射和模拟**

3. **分工边界**：
   ```
   逻辑层（STG）        →  物理层（ASTRA-sim）
   ─────────────────────────────────────────────
   并行策略（TP/DP/PP）  →  网络拓扑（Switch/Torus）
   通信模式（AllReduce） →  物理路由（Ring/Tree）
   计算量（FLOPs）       →  硬件性能（TFLOPS）
   通信量（Bytes）       →  网络带宽（GB/s）
   ```

4. **为什么这样设计**：
   - **解耦**：工作负载和硬件独立
   - **灵活**：同一工作负载可测试多种硬件
   - **可扩展**：新拓扑只需修改配置文件
   - **现实**：训练策略和硬件采购是独立决策

### ? 完整的测试流程

```bash
# 1. 生成工作负载（STG）
python main.py --output_dir workloads/ --output_name my_model \
    --tp 8 --dp 4 --pp 2

# 输出:
# - workloads/my_model.{0..63}.et
# - workloads/my_model.json

# 2. 准备拓扑配置（手动或使用模板）
# - configs/system_a100.txt
# - configs/network_dgx.json
# - configs/memory_default.json

# 3. 运行 ASTRA-sim
cd astra-sim/
./build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra \
    --workload-configuration=../workloads/my_model \
    --system-configuration=../configs/system_a100.txt \
    --network-configuration=../configs/network_dgx.json \
    --remote-memory-configuration=../configs/memory_default.json

# 4. 分析结果
# sys[0], 12345678 cycles
# sys[1], 12345690 cycles
# ...
# 平均: 12345684 cycles
# 通信时间: 40%
# 计算时间: 60%
```

希望这个详细的解释澄清了 STG 和 ASTRA-sim 的配合关系！

