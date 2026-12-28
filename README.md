# huawei_ict_shawnleo

华为 ICT 大赛 Ascend C 算子仓库。

## 算子列表

| 算子 | 说明 | 目录 |
| --- | --- | --- |
| MatrixAdd | 两个矩阵逐元素相加，`z = x + y` | [MatrixAdd](MatrixAdd) |

## MatrixAdd 算子

使用 `msopgen`（CANN 9.2.1）生成的 Ascend C 自定义算子工程，目标芯片 `Ascend910B`（`ai_core-ascend910B4`），支持 `float16` 和 `float32`，输入输出均为 `ND` 格式，支持任意形状（不要求 32 字节对齐）。

### 工程结构

```
MatrixAdd/
├── CMakeLists.txt
├── CMakePresets.json
├── build.sh
├── matrix_add.json            # msopgen 生成工程所用的 IR 定义
├── op_host/
│   └── matrix_add.cpp         # 算子原型注册、InferShape/InferDataType、Tiling
├── op_kernel/
│   ├── matrix_add.cpp         # Ascend C kernel 实现（双缓冲 + 多核切分）
│   └── matrix_add_tiling.h    # TilingData 结构
└── framework/                 # 框架插件（TensorFlow）
```

### 实现说明

- Tiling：在 host 侧按输入 shape 计算总元素数 `totalLength`，固定 `tileLength = 4096` 元素，按 tile 数量将任务分配到最多 8 个 AI Core（`blockDim`）。
- Kernel：每个 AI Core 以 2 级流水（`BUFFER_NUM = 2`）循环处理分到的 tile，使用 `DataCopy` / `Add` 完成搬运与逐元素加法；最后一个 tile 若不足 32 字节对齐，使用 `DataCopyPad` 精确搬运尾部数据。
- 数据类型：`float16`、`float32`。

### 编译

在已安装 CANN Toolkit（含 Ascend C 工具链）的 Linux 环境下执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际 CANN 安装路径修改
cd MatrixAdd
./build.sh
```

编译产物位于 `MatrixAdd/build_out/custom_opp_ubuntu_x86_64.run`。

> 注意：`MatrixAdd/CMakePresets.json` 中的 `ASCEND_CANN_PACKAGE_PATH` 为生成时的本机 CANN 路径，换环境编译时请改为当前环境的 CANN 安装路径。

### 安装

```bash
cd MatrixAdd/build_out
./custom_opp_ubuntu_x86_64.run
```

### 调用接口（aclnn）

安装后可通过 aclnn 接口调用：

```c
aclnnStatus aclnnMatrixAddGetWorkspaceSize(
    const aclTensor *x, const aclTensor *y, const aclTensor *out,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnMatrixAdd(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

计算语义：`out = x + y`，`x`、`y`、`out` 的 shape、dtype 保持一致。
