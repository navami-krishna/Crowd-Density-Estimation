import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io

def preprocess_image(image, target_size=(224, 224)):
    """Preprocess image for model input"""
    if isinstance(image, np.ndarray):
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        img = np.array(image.convert("RGB"))
    
    img = cv2.resize(img, target_size)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def generate_fake_density_map(count, shape=(56, 56)):
    """Generate a simple fake density map for demo purposes"""
    density = np.zeros(shape)
    num_points = min(int(count), 100)
    
    for _ in range(num_points):
        x = np.random.randint(0, shape[1])
        y = np.random.randint(0, shape[0])
        cv2.circle(density, (x, y), 3, 1.0, -1)
    
    density = cv2.GaussianBlur(density, (15, 15), 0)
    return density * (count / max(density.sum(), 1e-6))

def visualize_results(original_img, density_map, count):
    """Create visualization with original image + density map"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original image
    axes[0].imshow(original_img)
    axes[0].set_title(f"Original Image\nPredicted Count: {count:.0f}")
    axes[0].axis("off")
    
    # Density map
    im = axes[1].imshow(density_map, cmap='jet')
    axes[1].set_title("Estimated Density Map")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    
    plt.tight_layout()
    
    # Save to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    return buf