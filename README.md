# 敦煌壁画修复 LoRA 微调模型学习

本项目基于 **Stable Diffusion Inpainting** 模型，结合 **ControlNet (Canny)** 结构控制，使用 **LoRA (Low-Rank Adaptation)** 技术对 UNet 进行微调，旨在实现敦煌壁画的自动修复与复原。

主要特点：
- **底模**：`runwayml/stable-diffusion-inpainting`
- **控制条件**：`lllyasviel/control_v11p_sd15_canny` (线稿结构控制)
- **微调技术**：LoRA (仅训练 UNet 部分参数，高效轻量)
- **训练框架**：PyTorch Lightning + Diffusers + PEFT

---

## 目录

- [环境准备](#环境准备)
- [数据集准备](#数据集准备)
- [模型架构与流程](#模型架构与流程)
- [训练指南](#训练指南)
  - [配置参数](#配置参数)
  - [启动训练](#启动训练)
- [推理与修复](#推理与修复)
- [常见问题](#常见问题)

---

## 环境准备

本项目建议使用 Python 3.8+，并配置支持 CUDA 的 PyTorch 环境。

### 1. 安装依赖

可以通过以下命令安装所需依赖库：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118  # 请根据实际 CUDA 版本调整
pip install diffusers transformers accelerate safetensors datasets peft pytorch-lightning opencv-python pillow matplotlib tqdm pandas
```

**核心依赖说明**：
- `diffusers`: Hugging Face 扩散模型库
- `peft`: 参数高效微调库 (用于 LoRA)
- `pytorch-lightning`: 训练流程管理
- `controlnet_aux` (可选): 如果需要更复杂的预处理器

---

## 数据集准备

本项目设计用于处理敦煌壁画数据集（包含 GT 原图、Mask 掩码、Masked 损坏图）。
数据目录参考结构如下（需在代码中修改 `DATASET_ROOT`）：

```text
DATASET_ROOT/
└── 壁画挑战数据集/
    ├── train/
    │   ├── train_GT/         # [目标] 原始完好图像
    │   ├── train_mask/       # [输入] 损坏区域掩码 (白色=损坏)
    │   └── train_masked/     # [输入] 已损坏的图像
    └── test/
        ├── test_GT/
        ├── test_mask/
        └── test_masked/
```

**文件命名规则**：
同一张图片在三个文件夹下的文件名应包含相同的基础名称（basename），例如：
- GT: `001.jpg`
- Mask: `001_mask.jpg`
- Masked: `001_masked.jpg`

**数据预处理逻辑**：
- **线稿提取**：代码中包含 `SketchExtractor` 类，会自动从 GT 图像提取线稿（Canny/Sobel/混合策略），作为 ControlNet 的输入条件。
- **掩码处理**：掩码图像会被二值化（>127），白色区域表示需要修复的部分。

---

## 模型架构与流程

本模型采用了 **Inpainting + ControlNet + LoRA** 的组合策略：

1.  **输入**：
    - `Masked Image`: 损坏的壁画（作为 SD Inpainting 的输入）
    - `Mask`: 标示损坏区域（作为 SD Inpainting 的输入）
    - `Sketch`: 从 GT 提取的线稿（作为 ControlNet 的输入，提供结构引导）
    - `Prompt`: 固定提示词 "mural painting"（可扩展）

2.  **网络结构**：
    - **VAE**: 冻结，用于图像编解码。
    - **Text Encoder (CLIP)**: 冻结，用于编码提示词。
    - **ControlNet (Canny)**: 冻结，用于提取和注入结构信息。
    - **UNet**: **加载 LoRA 适配器**，仅训练 LoRA 参数，学习壁画的纹理和修复逻辑。

---

## 训练指南

### 配置参数

在 `DunhuangModel.ipynb` 的 `train_lora()` 函数中，你可以修改 `config` 字典来调整训练参数：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `batch_size` | 2 | 批次大小，显存不足请调小 |
| `image_size` | 512 | 训练图像分辨率 (512x512) |
| `learning_rate` | 2e-4 | LoRA 的学习率 |
| `lora_rank` | 4 | LoRA 的秩，越大参数越多但可能过拟合 |
| `lora_alpha` | 4 | LoRA 的缩放因子 |
| `max_epochs` | 50 | 训练轮数 |
| `accumulate_grad_batches` | 4 | 梯度累积步数，相当于变相增大 batch_size |

### 启动训练

1. 打开 `DunhuangModel.ipynb`。
2. 修改 **路径配置** 单元格中的 `DATASET_ROOT` 和 `WORKING_DIR` 为你的本地路径。
3. 运行所有单元格，或直接运行最后调用的 `train_lora()`。

训练过程中：
- Checkpoint 会保存在 `WORKING_DIR/models/` 下。
- 最终的 LoRA 权重会保存在 `WORKING_DIR/models/lora_final/`。

---

## 推理与修复

训练完成后，你可以使用保存的 LoRA 权重进行推理。以下是一个加载模型并修复图像的示例脚本：

```python
import torch
from diffusers import StableDiffusionInpaintPipeline, ControlNetModel
from peft import PeftModel
from PIL import Image
import numpy as np
import cv2

# 1. 准备路径
lora_path = "path/to/your/models/lora_final"
base_model = "runwayml/stable-diffusion-inpainting"
controlnet_model = "lllyasviel/control_v11p_sd15_canny"

# 2. 加载模型
print("Loading models...")
controlnet = ControlNetModel.from_pretrained(controlnet_model, torch_dtype=torch.float16)
pipe = StableDiffusionInpaintPipeline.from_pretrained(
    base_model,
    controlnet=controlnet,
    torch_dtype=torch.float16,
    safety_checker=None
)

# 3. 加载训练好的 LoRA
print(f"Loading LoRA from {lora_path}...")
pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
pipe.unet.merge_and_unload() # 可选：合并权重以加快推理
pipe.to("cuda")

# 4. 准备输入图像 (示例)
# 假设你已经加载了 image (PIL), mask (PIL)
# 并提取了 control_image (Canny edge map, PIL)
# image = Image.open(...)
# mask = Image.open(...)
# control_image = ... 

# 5. 推理
prompt = "mural painting, high quality, dunhuang style"
negative_prompt = "low quality, bad anatomy, worst quality"

result = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    image=image,
    mask_image=mask,
    control_image=control_image,
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]

result.save("repaired_result.png")
```

---
