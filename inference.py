import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from models.gaussian_vqunet import GaussianVqUnet
from utils.load_dataset import InputTargetDataset, denormalize_map
from utils.general import my_time, warmup, plot_ax

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 4
weights = "weights/gaussian_vqunet.pt"
input_dir = "dataset/input/"
target_dir = "dataset/target/"
save_imgs = True
results_dir = "results/"

# Load model
model = GaussianVqUnet(in_channels=1).to(device)
model.load_state_dict(torch.load(weights, map_location=device))
model.eval()

# Load dataset
dataset = InputTargetDataset(input_dir, target_dir)
loader = DataLoader(dataset, batch_size=batch_size)

# Warmup model
warmup(model, device=device)

inference_time = 0
for batch in tqdm(loader):
    names_batch = batch["name"]
    input_batch = batch["input"].to(device)
    target_batch = batch["target"].to(device)

    with torch.no_grad():
        start = my_time()
        pred_batch, _, _ = model(input_batch)
        inference_time += my_time() - start

    # Denormalization
    in_vmin = torch.tensor(dataset.global_input_vmin, device=device).view(1, 1, 1, 1)
    in_vmax = torch.tensor(dataset.global_input_vmax, device=device).view(1, 1, 1, 1)
    tg_vmin = torch.tensor(dataset.global_target_vmin, device=device).view(1, 1, 1, 1)
    tg_vmax = torch.tensor(dataset.global_target_vmax, device=device).view(1, 1, 1, 1)

    # Convert normalized data back to original scale
    input_batch_denorm = denormalize_map(input_batch, in_vmin, in_vmax)
    target_batch_denorm = denormalize_map(target_batch, tg_vmin, tg_vmax)
    pred_batch_denorm = denormalize_map(pred_batch, tg_vmin, tg_vmax)

    # Save visualization images 
    if save_imgs:
        os.makedirs(results_dir, exist_ok=True)

        for i, name in enumerate(names_batch):
            input_img = input_batch_denorm[i].squeeze().cpu().numpy()
            target_img = target_batch_denorm[i].squeeze().cpu().numpy()
            pred_img = pred_batch_denorm[i].squeeze().cpu().numpy()

            # Create figure with 3 subplots (Input / Target / Prediction)
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            plot_ax(axes[0], input_img, "Input")
            plot_ax(axes[1], target_img, "Target")
            plot_ax(axes[2], pred_img, "Recon")

            plt.tight_layout()
            base_name = os.path.splitext(name)[0]
            save_path = os.path.join(results_dir, f"{base_name}.png")
            plt.savefig(save_path, dpi=150)
            plt.close(fig)
            
print(f"Total inference time: {inference_time:.4f} s")