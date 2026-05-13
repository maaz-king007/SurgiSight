import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import segmentation_models_pytorch as smp
from dataset import SurgicalDataset

# --- CONFIGURATION ---
DATA_DIR = r"C:\MEDHACK_FINAL\custom_dataset\train"
BATCH_SIZE = 4
EPOCHS = 30
LR = 1e-4
NUM_CLASSES = 9      # UPDATED: Background + 8 labels = 9
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print(f"Starting Training on {DEVICE} with {NUM_CLASSES} classes...")

    # 1. Load Data
    full_dataset = SurgicalDataset(DATA_DIR, augment=True)
    
    # 90/10 Split
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    val_ds.dataset.augment = False 

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 2. Model
    model = smp.UnetPlusPlus(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=NUM_CLASSES,
    ).to(DEVICE)

    # 3. Optimization
    loss_fn = smp.losses.DiceLoss(mode='multiclass')
    optimizer = optim.AdamW(model.parameters(), lr=LR)

    # 4. Training Loop
    best_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for imgs, masks in loop:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = loss_fn(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                logits = model(imgs)
                val_loss += loss_fn(logits, masks).item()
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        print(f"Validation Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            # New filename for 9-class model
            torch.save(model.state_dict(), "best_model_9class.pth")
            print(">>> Saved Best Model!")

if __name__ == "__main__":
    main()