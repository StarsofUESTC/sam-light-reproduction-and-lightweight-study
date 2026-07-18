import torch
import cv2
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# 1. 检查设备
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 2. 加载模型（请确认 checkpoints 目录下有 sam_vit_b_01ec64.pth)
sam_checkpoint = "checkpoints/sam_vit_b_01ec64.pth"
model_type = "vit_b"

sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
mask_generator = SamAutomaticMaskGenerator(sam)

# 3. 读取图片（请在 sam-light 目录下放一张 test.jpg)
image = cv2.imread("test.jpg")
if image is None:
    print("错误：未找到 test.jpg,请将一张图片命名为 test.jpg 放在 sam-light 目录下")
    exit()
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 4. 自动生成掩码
masks = mask_generator.generate(image)
print(f"生成了 {len(masks)} 个掩码")

# 5. 可视化前几个掩码
overlay = image.copy().astype(float)
for i, m in enumerate(masks[:5]):
    color = (torch.rand(3) * 255).numpy()
    overlay[m["segmentation"]] = 0.4 * overlay[m["segmentation"]] + 0.6 * color

plt.figure(figsize=(10, 10))
plt.imshow(overlay.astype("uint8"))
plt.axis("off")
plt.title(f"SAM-ViT-B 自动分割: {len(masks)} 个掩码")
plt.show()