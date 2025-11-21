import torch
from torch.utils.data import DataLoader, random_split
from .dataset import NucleiDataset
from tqdm import tqdm


def train_unet(model, optimizer, criterion, epochs, batch_size, model_path, data_path):

  device = "cuda" if torch.cuda.is_available() else "cpu"
  model = model.to(device)
  train_dataset = NucleiDataset(data_path)

  generator = torch.Generator().manual_seed(17)
  train_dataset, val_dataset = random_split(train_dataset, [0.8, 0.2], generator=generator)

  train_dataloader = DataLoader(dataset=train_dataset,
                              batch_size=batch_size,
                              shuffle=True)
  val_dataloader = DataLoader(dataset=val_dataset,
                              batch_size=batch_size,
                              shuffle=True)

  for epoch in tqdm(range(epochs)):
    model.train()
    train_running_loss = 0
    for idx, img_mask in enumerate(tqdm(train_dataloader)):
        img = img_mask[0].float().to(device)
        mask = img_mask[1].float().to(device)

        y_pred = model(img)
        optimizer.zero_grad()

        loss = criterion(y_pred, mask)
        train_running_loss += loss.item()

        loss.backward()
        optimizer.step()

    train_loss = train_running_loss / (idx + 1)

    model.eval()
    val_running_loss = 0
    with torch.no_grad():
        for idx, img_mask in enumerate(tqdm(val_dataloader)):
            img = img_mask[0].float().to(device)
            mask = img_mask[1].float().to(device)

            y_pred = model(img)
            loss = criterion(y_pred, mask)

            val_running_loss += loss.item()

        val_loss = val_running_loss / (idx + 1)

    print("-"*30)
    print(f"Train Loss EPOCH {epoch+1}: {train_loss:.4f}")
    print(f"Valid Loss EPOCH {epoch+1}: {val_loss:.4f}")
    print("-"*30)

    torch.save(model.state_dict(), model_path)

    return {"train_loss":train_loss, "val_loss":val_loss}