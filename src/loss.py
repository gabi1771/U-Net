import torch.nn as nn

class DiceLoss(nn.Module):
    """
    Implémentation de la Dice Loss, conçue pour la segmentation binaire.
    """
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        # 'smooth' est une petite valeur pour éviter la division par zéro.
        self.smooth = smooth

    def forward(self, inputs, targets):
        # Flatten les tenseurs pour simplifier le calcul
        # inputs : les prédictions (probabilités après Sigmoid/Softmax)
        # targets : la vérité terrain (masques binaires 0 ou 1)
        inputs = inputs.contiguous().view(-1)
        targets = targets.contiguous().view(-1)

        # Intersection = Somme des produits des probabilités et des masques
        intersection = (inputs * targets).sum()

        # Le dénominateur est la somme des éléments des deux tenseurs
        dice_coefficient = (2. * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)

        # Dice Loss
        dice_loss = 1 - dice_coefficient

        return dice_loss
    
# Class Weighted Loss