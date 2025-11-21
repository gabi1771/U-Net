from src import *
from torch import optim
import torch.nn as nn
import os
from PIL import Image

# General param
mode = "train"
mapping_dataset = {"Nuclei": NucleiDataset}
model_path = "model/Unet_adam_bce"


### Train param
learning_rate = 3e-4
batch_size = 4 
epochs = 2
data_path = os.path.join(os.getcwd(),"data","data-science-bowl-2018", "stage1_train")
dataset = mapping_dataset["Nuclei"]
train_dataset = dataset(data_path)
model = UNet(in_channels=1, nb_classes=1)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.BCEWithLogitsLoss()

### Inference param
data_path = ""
image_name = ""
threshold = 0.5


if mode == "train":
    error_dict = train_unet(model, optimizer, criterion, epochs, batch_size, model_path, data_path)

elif mode == "inference":

    image, mask = retrieve_image_mask(data_path, image_name)    
    input_model_image = preprocess(image)
    predicted_mask = postprocess(inference(model, model_path, threshold))
    plot_image_mask(image, predicted_mask, mask)



