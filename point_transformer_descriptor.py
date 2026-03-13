import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from model.model import Backbone
from utils.data_loader import DescriptorPointCloudDataset
from utils.loss import descriptor_contrastive_loss
from utils.config import get_default_cfg

# ------------------------------------------------
# Config
# ------------------------------------------------

cfg = get_default_cfg()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

save_path = "descriptor_encoder.pth"
latest_path = "descriptor_encoder_latest.pth"

# ------------------------------------------------
# Model
# ------------------------------------------------

encoder = Backbone(cfg).to(device)

optimizer = torch.optim.Adam(
    encoder.parameters(),
    lr=1e-3
)

# ------------------------------------------------
# Dataset
# ------------------------------------------------

train_dataset = DescriptorPointCloudDataset(
    ply_folder="data/ply",
    num_points=cfg.num_point
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=4
)

# ------------------------------------------------
# Training
# ------------------------------------------------

best_loss = float("inf")

for epoch in range(1, 101):

    encoder.train()

    total_loss = 0

    pbar = tqdm(train_loader, desc=f"[Epoch {epoch}] Descriptor Training", leave=False)

    for view1, view2, _ in pbar:

        view1 = view1.to(device)   # [B, N, C]
        view2 = view2.to(device)

        # forward

        _, td1 = encoder(view1)
        _, td2 = encoder(view2)

        feat1 = td1[-1][1]   # [B,N,D]
        feat2 = td2[-1][1]

        # descriptor loss

        loss = descriptor_contrastive_loss(feat1, feat2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        pbar.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(train_loader)

    print(f"[Epoch {epoch}] Avg Loss: {avg_loss:.4f}")

    # ------------------------------------------------
    # Save latest checkpoint
    # ------------------------------------------------

    torch.save({
        "epoch": epoch,
        "encoder": encoder.state_dict(),
        "loss": avg_loss
    }, latest_path)

    # ------------------------------------------------
    # Save best checkpoint
    # ------------------------------------------------

    if avg_loss < best_loss:

        best_loss = avg_loss

        torch.save({
            "epoch": epoch,
            "encoder": encoder.state_dict(),
            "loss": best_loss
        }, save_path)

        print(f"✓ New best model saved at epoch {epoch} with loss {best_loss:.4f}")