import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from dataset import val_transform

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = smp.Unet(encoder_name='resnet34', in_channels=1, classes=1).to(device)
model.load_state_dict(torch.load('model_epoch_10.pth', map_location=device))
model.eval()

test_dir = 'data/chest_xray/test/PNEUMONIA'
if not os.path.exists(test_dir):
    test_dir = 'data/chest_xray/train/PNEUMONIA'

test_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpeg', '.jpg'))]
test_img = test_files[0]
img_path = os.path.join(test_dir, test_img)
print(f"🖼️ Testing: {test_img}")

orig_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
orig_img = cv2.resize(orig_img, (256, 256))

image_norm = val_transform(image=orig_img)['image'].unsqueeze(0).to(device)
with torch.no_grad():
    pred = torch.sigmoid(model(image_norm))
    pred_mask = (pred > 0.5).float().squeeze().cpu().numpy()

pred_mask_uint8 = (pred_mask * 255).astype(np.uint8)

# Buat Clinical Overlay berwarna merah (RGB)
orig_rgb = cv2.cvtColor(orig_img, cv2.COLOR_GRAY2RGB)
red_mask = np.zeros_like(orig_rgb)
red_mask[:, :, 0] = pred_mask_uint8  # Channel Merah (R)
overlay = cv2.addWeighted(orig_rgb, 0.75, red_mask, 0.35, 0)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(orig_img, cmap='gray')
plt.title('Original X-Ray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(pred_mask, cmap='Reds')
plt.title('Predicted Pneumonia Mask\n(Red = High Intensity Region)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title('Clinical Overlay\n(Red Tint = Predicted Region)')
plt.axis('off')

plt.tight_layout()
plt.savefig('prediction_result.png', dpi=150, bbox_inches='tight')
plt.show()

print("Saved visualization to prediction_result.png")