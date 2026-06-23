import os
import torch
from torchvision.datasets import MNIST
from torchvision import transforms
from torch.utils.data import DataLoader

import utils.utils as util
import utils.transformations as transformations

import biologicalClassifier as bio_model
from core.initializers import DatasetInitializer


def main():
    # --------- user config ----------
    SEED = 33
    BASE_DIR = "Path-to-Your-Dir/DCNet-V-1.0"  # change if needed
    DATA_DIR = os.path.join(BASE_DIR, "DATA")
    RES_DIR  = os.path.join(BASE_DIR, "RESULT", "YOUR_RUN_FOLDER")  # <-- change this
    CKPT_PATH = os.path.join(RES_DIR, "bioclassifier_weights.pth")
    # -------------------------------

    util.set_random_seed(SEED, deterministic=True)
    device = torch.device("cpu")

    if not os.path.isfile(CKPT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")

    # Build the same transform used in training
    d_transform = transformations.Compose([
        transformations.Scale(),
        transformations.ToVector(),
    ])

    # Build a model skeleton (same dims as student release)
    mnist_tr = MNIST(root=DATA_DIR, train=True, transform=transforms.ToTensor(), download=True)
    discr_init = DatasetInitializer(dataset=mnist_tr, transforms=d_transform, init_ratio=0.25)

    model = bio_model.BiologicalClassifier(
        input_dim=784,
        hidden_dim=1000,
        output_dim=10,
        data_initializer=discr_init,
        transform=d_transform,
        non_negative_strategy="shift",
        discrimination_config={"beta": 199 / 200},
    ).to(device)

    # Load checkpoint
    model.load_model(CKPT_PATH, include_training_state=True)
    model.eval()

    # Print checkpoint summary (lightweight)
    state = torch.load(CKPT_PATH, map_location="cpu")
    print("Checkpoint keys:", list(state.keys()))
    if "meta" in state:
        print("Meta:", state["meta"])

    # Optional: run one forward pass
    mnist_te = MNIST(root=DATA_DIR, train=False, transform=transforms.ToTensor(), download=True)
    loader = DataLoader(mnist_te, batch_size=1, shuffle=False)
    x, y = next(iter(loader))
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1).item()

    print(f"One-sample test: gt={int(y.item())}, pred={pred}, logits_shape={tuple(logits.shape)}")


if __name__ == "__main__":
    main()



