from torchvision import transforms

### Functions to pre-process and post-process data

def preprocess(image):
    """
    Take an input image (format PIL image) and return a format for the Unet
    """
    transforms.Compose(
        [transforms.Resize((512,512)),
        transforms.ToTensor()]
    )
    return transforms(image)


def postprocess(model_result):
    """
    Take the output model and return an image that can be plotted by matplotlib
    """
    return model_result.squeeze().cpu().numpy()
