import matplotlib.pyplot as plt
from PIL import Image
import os
import glob
import numpy as np

def plot_image_mask(original_image, predicted_mask, original_mask):
    """
    Takes the image as numpy format (the one from the postprocess function)
    """
    fig, axes = plt.subplots(1,2,figsize=(6,18))
    ax = axes[0, 0] 
    ax.imshow(original_image)
    ax.set_title('Original Image')
    ax.axis('off')

    ax = axes[0, 1] 
    ax.imshow(predicted_mask, cmap='gray')
    ax.set_title('Predicted Mask')
    ax.axis('off')

    ax = axes[0, 2] 
    ax.imshow(original_mask, cmap='gray')
    ax.set_title('True Mask')
    ax.axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


def retrieve_image_mask(data_path, image_name):
        # Pretreat input
    image = Image.open(os.path.join(data_path, image_name, "images", f"{image_name}.png")).convert("L")
    
    masks_dir = os.path.join(data_path, image_name, 'masks')
    mask_files = glob.glob(os.path.join(masks_dir, '*.png'))

    first_mask_np = np.array(Image.open(mask_files[0]).convert("L"), dtype=np.uint8)
    final_mask_np = np.zeros_like(first_mask_np)

    for mask in mask_files:
      current_mask_np = np.array(Image.open(mask).convert("L"), dtype=np.uint8)
      final_mask_np = np.maximum(final_mask_np, current_mask_np)

    mask = Image.fromarray(final_mask_np).convert("L")

    return image, mask