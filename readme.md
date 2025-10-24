P4 专属开发文档 (架构师 & 训练师)

你好 P4！根据5人团队任务分配方案，你是方法二 (CNN) 的开发主力。

你的核心职责是：实现、搭建和训练深度学习模型。你将与 P5 (实验主力) 密切合作。

这是一个为你量身定制的开发顺序和任务清单。

P4 的开发顺序 (Workflow)

你的工作不是孤立的。你必须按照这个顺序与 P5 (数据工程师) 和 P1 (协调人) 协作：

阶段一：准备与搭建 (第 1-2 天)

[P4] 搭建 Git 仓库与环境：

立即行动：与 P5 建立一个共享的 Git 仓库 (例如 GitHub)。

任务: 你来创建 main 分支和一个 develop 分支。

任务: 创建 Python 虚拟环境 (如 venv 或 conda)，安装 PyTorch, TorchVision, OpenCV, NumPy。

产出: requirements.txt 文件。P5 必须使用这个文件来同步环境。

[P4] 搭建模型框架 (等待 P5)：

任务: 创建你的核心脚本 train.py。

行动: 导入 PyTorch，从 torchvision.models.detection 加载一个预训练的 Faster R-CNN 模型。

行动: 编写模型的修改部分：替换掉原始的分类器头部（COCO 有 91 类），使其适应我们的 12 类昆虫 + 1 个背景 = 13 类。

依赖: 你需要等待 P5 完成 dataset.py（数据加载器），才能真正开始训练。

阶段二：集成与基线测试 (第 2-3 天)

[P4 + P5] 首次集成：

任务: 将 P5 的 dataset.py 导入到你的 train.py 中。

目标: 跑通一个训练步骤（forward + backward pass）而不报错。

行动: P4 负责模型部分，P5 负责数据部分，两人一起调试，直到数据能成功送入模型。

[P4] 编写推理脚本：

任务: 创建 predict.py。

行动: 这个脚本需要能：

加载你训练好的模型（.pth 文件）。

读取一张测试图像。

输出预测的边界框 (bounding boxes) 和类别。

[P4 + P5] 跑通基线 (端到端测试)：

目标: 获得你们的第一组 mAP 分数。

行动:

P4：使用 train.py 在小部分数据（例如 50%）上训练一个“玩具模型”。

P4：使用 predict.py 对验证集进行预测。

P5: 使用 P1 的通用评估框架 (evaluate.py) 来计算 mAP。

检查点: 此时，你们的整套 CNN 流程（训练 -> 推理 -> 评估）已经全部打通。

阶段三：迭代与优化 (第 4-7 天)

[P4] 优化模型与训练：

任务: 这是你的核心工作。你现在与 P5 并行工作。

行动:

模型方面: 尝试不同的骨干网络 (Backbone)，例如 ResNet-101 vs ResNet-50。

训练方面: 调整损失函数；研究高级训练策略（例如：高级方法中的鲁棒性测试，如添加噪声）。

编码: 确保 train.py 能保存训练日志 (loss 变化) 和模型权重。

[P5] (并行) 运行实验：

P5 将使用你的 train.py 脚本，去尝试不同的数据增强、学习率、批量大小 (batch size) 等。

你需要: 确保你的脚本足够健壮，易于 P5 使用。

阶段四：交付与撰写 (第 8-10 天)

[P4] 交付最终模型：

任务: P5 会告诉你哪个实验配置效果最好。你负责在完整的训练集上运行最终的训练，生成最终模型。

产出: 最终的 model.pth (注意：不要提交这个文件，但 P1 需要用它来录制 Demo)。

[P4] 撰写与录制：

任务: 撰写你负责的报告部分。

报告: 撰写**“方法 (Methods)”章节中关于方法二 (CNN / Faster R-CNN)** 的所有技术细节。

视频: 录制你自己的演讲部分，讲解方法二 (CNN) 的技术实现。

P4 专属：技术实现细节 (Faster R-CNN)

1. 目标

在 PyTorch 中使用一个在 COCO 数据集上预训练的 Faster R-CNN (ResNet-50 FPN) 模型，并将其微调 (Fine-tune) 以适应 AgroPest-12 数据集。

2. 预训练模型网址

PyTorch TorchVision 官方文档:

Faster R-CNN - TorchVision Models

如何加载模型 (你的 train.py 核心代码):

import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# 1. 加载一个在 COCO 上预训练好的模型
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)

# --- 这是 P4 的核心修改 ---

# 2. 获取分类器头部的输入特征数
in_features = model.roi_heads.box_predictor.cls_score.in_features

# 3. 替换掉预训练的头部 (Head)
# 我们有 12 个昆虫类别 + 1 个背景类别 = 13 类
num_classes = 13 

model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

# --- 修改完成 ---

# 4. (可选) 将模型移动到 GPU
# device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
# model.to(device)


3. 你在报告中需要解释什么

为什么选择 Faster R-CNN: 解释它是一个两阶段 (two-stage) 检测器，以高精度著称。

什么是“预训练”: 解释你利用了在 COCO 数据集上学到的通用特征（如边缘、形状）。

什么是“微调” (Fine-tuning): 解释你如何替换了分类器头部（如上文代码所示），并使用 AgroPest-12 数据集“回锅”训练，使模型专注于昆虫检测。

你的骨干网络 (Backbone): ResNet-50 + FPN (特征金字塔网络)。

4. 可能遇到的问题

P5 的 dataset.py 格式错误:

问题: Faster R-CNN 需要非常特定格式的 targets（标签）。每个 target 必须是一个包含 boxes 和 labels 键的字典。

P4 的行动: 你必须和 P5 密切沟通，确保 P5 的数据加载器返回的 targets 格式正确无误。

显存不足 (CUDA out of memory):

问题: Faster R-CNN 非常消耗显存。

P4 的行动: 在 train.py 中减小批量大小 (Batch Size) (例如减到 2 或 4)。

模型不收敛 (Loss 不下降):

P4 的行动:

检查 P5 的数据标签是否正确。

检查你的学习率 (Learning Rate) 是否过高。对于微调，一个较小的学习率（如 0.001）通常是好的开始。