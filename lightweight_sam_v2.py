import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# 导入官方 SAM 的组件（需要先 pip install segment-anything）
from segment_anything import sam_model_registry

class LightweightSAMWithOfficialDecoder(nn.Module):
    """
    轻量级 SAM：ResNet-18 图像编码器 + 官方提示编码器 & 掩码解码器
    """
    def __init__(self, checkpoint_path="checkpoints/sam_vit_b_01ec64.pth"):
        super().__init__()
        # ---------- 图像编码器（轻量级）----------
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # 取前四个 stage，输出 256 通道，1/16 分辨率
        self.image_encoder = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1,  # 64
            backbone.layer2,  # 128
            backbone.layer3,  # 256
        )
        # 适配层：将 256 通道映射到 SAM 所需的 256 通道，并调整空间尺寸
        # SAM 期望的特征图大小为 64×64（输入 1024×1024 时）
        # 我们这里假设输入 512×512，输出 32×32，需要上采样到 64×64
        self.adapter = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1),
            nn.Upsample(size=(64, 64), mode='bilinear', align_corners=False),
        )

        # ---------- 加载官方 SAM 的提示编码器和掩码解码器 ----------
        # 先加载官方 SAM 模型（仅用于获取预训练权重）
        sam = sam_model_registry["vit_b"](checkpoint=checkpoint_path)
        # 提取官方提示编码器和掩码解码器
        self.prompt_encoder = sam.prompt_encoder
        self.mask_decoder = sam.mask_decoder
        # 冻结官方组件的权重（可选，保持轻量）
        for param in self.prompt_encoder.parameters():
            param.requires_grad = False
        for param in self.mask_decoder.parameters():
            param.requires_grad = False

        # 记录图像编码器的输出尺寸（用于后续处理）
        self.image_embedding_size = 64

    def forward(self, image, points=None, boxes=None, masks=None):
        """
        输入：
            image: (B,3,H,W) 归一化图像（建议 H=W=512）
            points: (B,N,2) 归一化坐标 [0,1] 或 None
            boxes: (B,4) 归一化坐标 (x1,y1,x2,y2) 或 None
            masks: (B,1,H,W) 粗糙掩码或 None
        输出：
            low_res_masks: (B,1,256,256) 低分辨率掩码 logits
        """
        # 1. 图像编码
        features = self.image_encoder(image)          # (B,256, H/16, W/16)
        features = self.adapter(features)             # (B,256,64,64)

        # 2. 构造官方 PromptEncoder 需要的输入格式
        if points is not None:
            # points 应为 (coords, labels) 元组
            point_coords = points  # (B,N,2)
            point_labels = torch.ones(point_coords.shape[:2], device=point_coords.device)
            prompt_points = (point_coords, point_labels)
        else:
            prompt_points = None

        if boxes is not None:
            # boxes: (B,4) -> (B,1,4)
            prompt_boxes = boxes.unsqueeze(1)
        else:
            prompt_boxes = None

        if masks is not None:
            prompt_masks = masks
        else:
            prompt_masks = None

        # 3. 提示编码（使用官方 PromptEncoder）
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=prompt_points,
            boxes=prompt_boxes,
            masks=prompt_masks,
        )

        # 4. 掩码解码（使用官方 MaskDecoder）
        low_res_masks, iou_predictions = self.mask_decoder(
            image_embeddings=features,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        return low_res_masks

# ========== 使用示例（改进版：增加调试信息和低阈值可视化） ==========
if __name__ == "__main__":
    # 初始化模型
    model = LightweightSAMWithOfficialDecoder(
        checkpoint_path="checkpoints/sam_vit_b_01ec64.pth"
    )
    model.eval()

    # 加载并预处理图像
    img_path = "test.jpg"
    img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = img.size  # 原始尺寸

    transform = T.Compose([
        T.Resize((512, 512)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img).unsqueeze(0)  # (1,3,512,512)

    # ---- 测试点提示 ----
    print("测试点提示...")
    points = torch.tensor([[[0.5, 0.5]]])  # 中心点
    with torch.no_grad():
        masks = model(input_tensor, points=points)
    prob_map = torch.sigmoid(masks)[0, 0].numpy()
    print(f"点提示 - 最大置信度: {prob_map.max():.4f}")

    # 可视化：原图+红点 + 掩码（阈值0.01）
    img_np = np.array(img)
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(img_np)
    pt_x, pt_y = points[0,0,0].item() * orig_w, points[0,0,1].item() * orig_h
    plt.scatter(pt_x, pt_y, s=150, c='red', marker='*', edgecolors='white', linewidth=2)
    plt.title("Point Prompt")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    # 使用极低阈值 0.01 显示任何微弱信号
    mask_disp = (prob_map > 0.01).astype(np.float32)
    plt.imshow(mask_disp, cmap='gray')
    plt.title(f"Mask (max conf={prob_map.max():.3f})")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("output_point_mask.png", dpi=150)
    plt.close()
    print("已保存 output_point_mask.png")

    # ---- 测试框提示 ----
    print("测试框提示...")
    boxes = torch.tensor([[0.2, 0.2, 0.8, 0.8]])  # 归一化框
    with torch.no_grad():
        masks_box = model(input_tensor, boxes=boxes)
    prob_map_box = torch.sigmoid(masks_box)[0, 0].numpy()
    print(f"框提示 - 最大置信度: {prob_map_box.max():.4f}")

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(img_np)
    # 绘制框
    x1, y1, x2, y2 = boxes[0].tolist()
    rect = plt.Rectangle((x1*orig_w, y1*orig_h), (x2-x1)*orig_w, (y2-y1)*orig_h,
                         linewidth=2, edgecolor='blue', facecolor='none')
    plt.gca().add_patch(rect)
    plt.title("Box Prompt")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    mask_disp_box = (prob_map_box > 0.01).astype(np.float32)
    plt.imshow(mask_disp_box, cmap='gray')
    plt.title(f"Mask (max conf={prob_map_box.max():.3f})")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("output_box_mask.png", dpi=150)
    plt.close()
    print("已保存 output_box_mask.png")

    # ---- 测试掩码提示 ----
    print("测试掩码提示...")
    dummy_mask = torch.ones((1, 1, 256, 256)) * 0.5  # 粗糙掩码（尺寸已修正）
    with torch.no_grad():
        masks_mask = model(input_tensor, masks=dummy_mask)
    prob_map_mask = torch.sigmoid(masks_mask)[0, 0].numpy()
    print(f"掩码提示 - 最大置信度: {prob_map_mask.max():.4f}")

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(img_np)
    plt.title("Mask Prompt (dummy)")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    mask_disp_mask = (prob_map_mask > 0.01).astype(np.float32)
    plt.imshow(mask_disp_mask, cmap='gray')
    plt.title(f"Mask (max conf={prob_map_mask.max():.3f})")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("output_mask_prompt.png", dpi=150)
    plt.close()
    print("已保存 output_mask_prompt.png")

    print("所有提示测试完成。")