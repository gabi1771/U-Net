import torch
from PIL import Image
import os
import glob
import numpy as np

def inference(model, model_path, threshold):

    # Infer correct mask
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.load_state_dict(torch.load(model_path))
    model = model.to(device)
    model.eval() # Set the model to evaluation mode

    with torch.no_grad():
        image = image.to(device)
        predicted_mask_logits = model(image)
    # Convert logits to probabilities and then to binary mask
    predicted_mask_prob = torch.sigmoid(predicted_mask_logits)
    predicted_mask = (predicted_mask_prob > threshold).float() # Threshold at 0.5

    return predicted_mask


