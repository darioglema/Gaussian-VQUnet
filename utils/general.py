import time
import torch

def my_time():
    """
    Returns the current time.
    If CUDA is available, synchronizes GPU operations first to ensure accurate timing.
    This is necessary because CUDA operations are asynchronous by default.
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()

def warmup(model, device, shape=(1, 1, 480, 480), n_warmup=5):
    """
    Performs warmup passes on the model using a black image.

    Args:
        model: PyTorch model
        device: torch.device
        shape: input tensor shape (B, C, H, W)
        n_warmup: number of warmup iterations

    Returns:
        None
    """
    model.eval() 

    x = torch.zeros(shape, device=device)

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x) 

    # Ensure all GPU operations are finished
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        
# Helper function for plotting
def plot_ax(ax, img, title, vmin=None, vmax=None):
    im = ax.imshow(img, cmap='viridis', vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis('off')
    return im