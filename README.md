# VGG13 实现与 CIFAR-10 图像分类

本项目用 PyTorch 实现了适配 CIFAR-10 的 VGG13，包含从头训练、保存模型权重和导出测试样例的流程。仓库附带 `weights.pth`，可以直接加载权重查看预测结果，也可以用同一份代码重新训练。

## 模型与数据

- **CIFAR-10** 包含 50,000 张训练图像和 10,000 张测试图像，共 10 类。图像以 `3 × 32 × 32` 的 RGB 张量输入模型，像素值经 `ToTensor()` 缩放到 `[0, 1]`。
- **VGG13** 由 5 个卷积块和 3 个全连接层组成。每个卷积块含 2 个 `3 × 3` 卷积，池化后将空间尺寸减半，最终得到 `512 × 1 × 1` 的特征。分类头将特征映射为 10 个类别的分数。
- **测试脚本**按测试集顺序查找第一张预测正确的图像和第一张预测错误的图像，将它们保存为 PNG。找到两张图后脚本结束，因此输出只反映所选样例的预测结果。

## 复现步骤

以下命令以 Windows PowerShell 为例，均在仓库根目录运行。训练脚本需要支持 CUDA 的 NVIDIA GPU 及兼容 CUDA 12.8 的驱动。只查看已有权重的预测结果时，可以使用 CPU。

### 1. 获取代码并安装依赖

安装 uv 后执行以下命令。如果已经打开项目目录，跳过前两行。 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)

```powershell
git clone https://github.com/SuperSummer07/VGG13.git
cd VGG13
uv sync --locked --python 3.12
```

如果检出的版本缺少 `pyproject.toml` 或 `uv.lock`，在仓库根目录执行以下命令安装对应的 CUDA 依赖。

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128" "torchvision==0.26.0+cu128"
```

开始训练前，确认 PyTorch 能识别 GPU，预期输出为 `True`。

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

首次运行训练或预测脚本时，`torchvision` 会自动下载并解压 CIFAR-10 到 `data/`。如果下载失败，可手动将压缩包保存为 `data/cifar-10-python.tar.gz` 后重新运行。 [下载 CIFAR-10 Python 版](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz)

若解压时报 `PermissionError`，请确认当前用户可写入 `data/` 及其中的 `cifar-10-batches-py/`。

### 2. 使用已有权重生成预测样例

```powershell
.\.venv\Scripts\python.exe -X utf8 test_img.py
```

脚本读取根目录的 `weights.pth`，并将图片写入 `test_samples/`。文件名中的 `conf` 是模型对所选类别给出的 Softmax 概率，保留四位小数。目录中有旧图片时，可以按终端打印的文件名查看本次结果。

| 仓库中的样例 | 真实类别 | 预测类别 | `conf` |
| --- | --- | --- | --- |
| [预测正确的图片](test_samples/correct_label-cat_conf-1.0000.png) | 猫（`cat`） | 猫（`cat`） | 1.0000 |
| [预测错误的图片](test_samples/true-automobile_pred-truck_conf-0.7792.png) | 汽车（`automobile`） | 卡车（`truck`） | 0.7792 |

没有 NVIDIA GPU 时，可安装 CPU 版 PyTorch，直接执行推理。

```powershell
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu\Scripts\python.exe --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0" "torchvision==0.26.0"
.\.venv-cpu\Scripts\python.exe -X utf8 test_img.py
```

### 3. 从头训练

```powershell
.\.venv\Scripts\python.exe train.py
```

| 训练参数 | 默认值 |
| --- | --- |
| 训练轮数 | 30 |
| 批大小 | 32 |
| 损失函数 | 交叉熵（`CrossEntropyLoss`） |
| 优化器 | Adam |
| 学习率 | `1e-4` |

每轮结束后，终端会打印训练集的平均损失。训练结束时会将模型参数保存到 `weights.pth`，覆盖原有权重。如果要保留仓库附带的权重，请先备份。训练结束后再次执行 `test_img.py`，即可查看新模型的预测样例。训练未固定随机种子，损失和预测样例可能随运行而变化。

## 主要文件

| 文件 | 用途 |
| --- | --- |
| `vgg_model.py` | 定义卷积特征提取网络和分类头 |
| `vgg_data.py` | 加载 CIFAR-10，创建训练和测试数据加载器 |
| `train.py` | 训练模型并保存权重 |
| `test_img.py` | 加载权重并导出测试样例 |
| `weights.pth` | 已训练的模型权重 |
