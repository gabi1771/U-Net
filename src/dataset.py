import os
from PIL import Image, ImageFilter
from torch.utils.data.dataset import Dataset
from torchvision import transforms
import glob
import numpy as np
import torchvision.transforms.functional as F


class NucleiDataset(Dataset):
  def __init__(self, root_path):
    self.root_path = root_path
    self.image_ids = os.listdir(root_path)
    self.transform = transforms.Compose(
        [transforms.Resize((512,512)),
        transforms.ToTensor()]
    )

    self.augmentation_funcs = [
    # 0. Original (Fonction identité)
    lambda img, msk: (img, msk),

    # 1. Rotation 90° (Géométrique : s'applique aux deux)
    # T.InterpolationMode.NEAREST est crucial pour le masque
    lambda img, msk: (F.rotate(img, 90, interpolation=transforms.InterpolationMode.BILINEAR),
                      F.rotate(msk, 90, interpolation=transforms.InterpolationMode.NEAREST)),

    # 2. Rotation 180° (Géométrique : s'applique aux deux)
    lambda img, msk: (F.rotate(img, 180, interpolation=transforms.InterpolationMode.BILINEAR),
                      F.rotate(msk, 180, interpolation=transforms.InterpolationMode.NEAREST)),

    # 5. Flou (Blurring) (Texture : s'applique à l'image seule) - Flou de rayon 1
    lambda img, msk: (img.filter(ImageFilter.GaussianBlur(radius=5)), msk)
]

    # Le facteur d'augmentation est le nombre de transformations
    self.aug_factor = len(self.augmentation_funcs)

  def __len__(self):
    return len(self.image_ids) * self.aug_factor

  def __getitem__(self, index):
    image_index = index // self.aug_factor
    aug_index = index % self.aug_factor

    image_id = self.image_ids[image_index]

    #IMAGE
    image = Image.open(os.path.join(self.root_path, image_id, 'images', f"{image_id}.png")).convert("L")

    #MASKS
    masks_dir = os.path.join(self.root_path, image_id, 'masks')
    mask_files = glob.glob(os.path.join(masks_dir, '*.png'))

    first_mask_np = np.array(Image.open(mask_files[0]).convert("L"), dtype=np.uint8)
    final_mask_np = np.zeros_like(first_mask_np)

    for mask in mask_files:
      current_mask_np = np.array(Image.open(mask).convert("L"), dtype=np.uint8)
      final_mask_np = np.maximum(final_mask_np, current_mask_np)

    mask = Image.fromarray(final_mask_np).convert("L")

    # --- 2. Application de la Transformation Demandée ---
    aug_func = self.augmentation_funcs[aug_index]
    image, mask = aug_func(image, mask)

    return self.transform(image), self.transform(mask)
  

