"""OpenCV image preprocessing, shared by training and the app so both match."""
import cv2
import numpy as np
import torch

IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet statistics
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes into an 8-bit RGB array."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read this file as an image.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)


def augment(img: np.ndarray) -> np.ndarray:
    """Satellite tiles have no fixed 'up', so flips and 90-degree turns are safe."""
    if torch.rand(1).item() < 0.5:
        img = cv2.flip(img, 1)
    if torch.rand(1).item() < 0.5:
        img = cv2.flip(img, 0)
    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        img = cv2.rotate(img, [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180,
                               cv2.ROTATE_90_COUNTERCLOCKWISE][k - 1])
    # mild brightness/contrast jitter
    alpha = 0.85 + 0.3 * torch.rand(1).item()
    beta = -15 + 30 * torch.rand(1).item()
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """RGB uint8 (H, W, 3) -> normalised float tensor (3, 224, 224)."""
    x = (resize(img).astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())
