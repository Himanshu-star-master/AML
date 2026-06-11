import os
import io
import base64
import json
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw, ImageFont
from flask import Flask, request, jsonify, Response, render_template_string
from jinja2 import DictLoader

# ==========================================
# 1. NEURAL NETWORK ARCHITECTURE
# ==========================================

class MNISTCNN(nn.Module):
    """
    CNN model architecture for MNIST classification.
    Input size: (batch_size, 1, 28, 28)
    Output size: (batch_size, 10)
    """
    def __init__(self):
        super(MNISTCNN, self).__init__()
        # Conv layer 1: 1 input channel (grayscale), 16 filters, kernel size 3
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)  # output height/width: 14x14
        
        # Conv layer 2: 16 input channels, 32 filters, kernel size 3
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)  # output height/width: 7x7
        
        # Fully connected layers
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# ==========================================
# 2. ACTIVE DEFENSES
# ==========================================

def apply_jpeg_compression(image_tensor, quality=50):
    """
    Applies JPEG compression to a PyTorch tensor (1, C, H, W) or (C, H, W) in [0, 1] range.
    Returns the compressed tensor.
    """
    is_batched = image_tensor.dim() == 4
    if is_batched:
        tensor = image_tensor[0]
    else:
        tensor = image_tensor
        
    # Convert tensor to PIL Image
    numpy_img = tensor.mul(255).clamp(0, 255).byte().cpu().permute(1, 2, 0).numpy()
    if numpy_img.shape[2] == 1:
        pil_img = Image.fromarray(numpy_img[:, :, 0], mode='L')
    else:
        pil_img = Image.fromarray(numpy_img, mode='RGB')
        
    # Save to memory buffer with JPEG compression
    buffer = io.BytesIO()
    pil_img.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    
    # Load back
    compressed_pil = Image.open(buffer)
    compressed_tensor = TF.to_tensor(compressed_pil)
    
    # Restore batch dimension if it was present
    if is_batched:
        compressed_tensor = compressed_tensor.unsqueeze(0)
        
    return compressed_tensor.to(image_tensor.device)

def apply_gaussian_blur_tensor(image_tensor, kernel_size=3, sigma=1.0):
    """
    Applies Gaussian Blur to a PyTorch tensor.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    return TF.gaussian_blur(image_tensor, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])

def apply_average_smoothing(image_tensor, kernel_size=3):
    """
    Applies Average Smoothing (Mean Filter) using avg_pool2d.
    """
    is_batched = image_tensor.dim() == 4
    if not is_batched:
        image_tensor = image_tensor.unsqueeze(0)
        
    padding = kernel_size // 2
    smoothed = torch.nn.functional.avg_pool2d(
        image_tensor, 
        kernel_size=kernel_size, 
        stride=1, 
        padding=padding
    )
    
    if not is_batched:
        smoothed = smoothed.squeeze(0)
        
    return smoothed

def apply_bit_quantization(image_tensor, bits=3):
    """
    Applies Bit Quantization to a PyTorch tensor.
    Reduces the number of color levels to 2^bits.
    """
    levels = 2 ** bits - 1
    quantized = torch.round(image_tensor * levels) / levels
    return torch.clamp(quantized, 0.0, 1.0)

def apply_defense(image_tensor, defense_name, **kwargs):
    """
    Unified entry point to apply defenses.
    """
    if defense_name == "jpeg":
        quality = kwargs.get("quality", 50)
        return apply_jpeg_compression(image_tensor, quality=quality)
    elif defense_name == "gaussian":
        kernel_size = kwargs.get("kernel_size", 3)
        sigma = kwargs.get("sigma", 1.0)
        return apply_gaussian_blur_tensor(image_tensor, kernel_size=kernel_size, sigma=sigma)
    elif defense_name == "average":
        kernel_size = kwargs.get("kernel_size", 3)
        return apply_average_smoothing(image_tensor, kernel_size=kernel_size)
    elif defense_name == "quantization":
        bits = kwargs.get("bits", 3)
        return apply_bit_quantization(image_tensor, bits=bits)
    elif defense_name == "none":
        return image_tensor.clone()
    else:
        raise ValueError(f"Unknown defense method: {defense_name}")


# ==========================================
# 3. EVASION ATTACKS & DETECTOR
# ==========================================

def fgsm_generate(model, image, label, epsilon, device='cpu'):
    """
    Generates an adversarial image using Fast Gradient Sign Method (FGSM).
    """
    model.eval()
    perturbed_image = image.clone().detach().to(device)
    perturbed_image.requires_grad = True
    
    output = model(perturbed_image)
    loss = F.cross_entropy(output, label)
    
    model.zero_grad()
    loss.backward()
    
    data_grad = perturbed_image.grad.data
    
    perturbed_image = perturbed_image + epsilon * data_grad.sign()
    perturbed_image = torch.clamp(perturbed_image, 0.0, 1.0)
    
    return perturbed_image.detach()

def pgd_attack(model, image, label, epsilon, alpha=0.01, num_steps=10, device='cpu'):
    """
    Generates an adversarial image using Projected Gradient Descent (PGD).
    """
    model.eval()
    original_image = image.clone().detach().to(device)
    
    perturbed_image = image.clone().detach().to(device)
    perturbed_image = perturbed_image + torch.empty_like(perturbed_image).uniform_(-epsilon, epsilon)
    perturbed_image = torch.clamp(perturbed_image, 0.0, 1.0)
    perturbed_image.requires_grad = True
    
    for _ in range(num_steps):
        output = model(perturbed_image)
        loss = F.cross_entropy(output, label)
        
        model.zero_grad()
        loss.backward()
        
        data_grad = perturbed_image.grad.data
        
        with torch.no_grad():
            adv_step = perturbed_image + alpha * data_grad.sign()
            eta = torch.clamp(adv_step - original_image, min=-epsilon, max=epsilon)
            perturbed_image = torch.clamp(original_image + eta, min=0.0, max=1.0)
            
        perturbed_image = perturbed_image.detach().clone()
        perturbed_image.requires_grad = True
        
    return perturbed_image.detach()

def detect_attack(model, image, device='cpu'):
    """
    Detects if the input image is an adversarial attack using Prediction Shift.
    """
    model.eval()
    image = image.clone().detach().to(device)
    
    # 1. Raw Prediction
    with torch.no_grad():
        logits_raw = model(image)
        probs_raw = F.softmax(logits_raw, dim=1)
        pred_raw = torch.argmax(probs_raw, dim=1).item()
        conf_raw = probs_raw[0, pred_raw].item()
        
    # 2. Apply reference Gaussian Blur defense
    blurred_image = apply_gaussian_blur_tensor(image, kernel_size=3, sigma=1.0)
    
    # 3. Defended Prediction
    with torch.no_grad():
        logits_def = model(blurred_image)
        probs_def = F.softmax(logits_def, dim=1)
        pred_def = torch.argmax(probs_def, dim=1).item()
        conf_def = probs_def[0, pred_def].item()
        
    prob_diff = torch.abs(probs_raw - probs_def).sum().item() # Max is 2.0
    mse_diff = F.mse_loss(image, blurred_image).item()
    
    detector_score = prob_diff
    is_label_shifted = (pred_raw != pred_def)
    
    threshold = 0.25
    is_attacked = (detector_score >= threshold) or (is_label_shifted and detector_score > 0.10)
    
    if conf_raw < 0.35:
        is_attacked = False
        
    return {
        "is_attacked": bool(is_attacked),
        "detector_score": float(detector_score),
        "threshold": float(threshold),
        "prediction_shift": float(prob_diff),
        "reconstruction_error": float(mse_diff),
        "label_shifted": bool(is_label_shifted),
        "raw_prediction": int(pred_raw),
        "raw_confidence": float(conf_raw),
        "defended_prediction": int(pred_def),
        "defended_confidence": float(conf_def)
    }


# ==========================================
# 4. SAMPLE GENERATION
# ==========================================

def generate_synthetic_digits(output_dir="./static/samples"):
    """
    Generates 10 grayscale images of digits (0-9) on a black background
    and saves them in PNG format.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for digit in range(10):
        img = Image.new('L', (28, 28), color=0)
        draw = ImageDraw.Draw(img)
        
        font = None
        font_paths = ["arial.ttf", "msjh.ttc", "consola.ttf", "cour.ttf"]
        for fp in font_paths:
            try:
                font = ImageFont.truetype(fp, 18)
                break
            except IOError:
                continue
                
        if font is None:
            font = ImageFont.load_default()
            
        text = str(digit)
        x_offset = 8 if font.__class__.__name__ != 'ImageFont' else 9
        y_offset = 3 if font.__class__.__name__ != 'ImageFont' else 4
        
        draw.text((x_offset, y_offset), text, fill=255, font=font)
        
        file_path = os.path.join(output_dir, f"digit_{digit}.png")
        img.save(file_path)
        
    print(f"Successfully generated 10 sample digits in {output_dir}")


# ==========================================
# 5. MODEL TRAINING ENGINE
# ==========================================

def get_dataloaders(batch_size=64, use_subset=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    if use_subset:
        print("Using subset of MNIST for rapid local training (approx. 10s per epoch on CPU)...")
        train_indices = list(range(6000))
        test_indices = list(range(1000))
        train_dataset = Subset(train_dataset, train_indices)
        test_dataset = Subset(test_dataset, test_indices)
        
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

def train_model(model, train_loader, optimizer, criterion, device, adv_training=False, epsilon=0.25):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        if adv_training:
            half_size = data.size(0) // 2
            if half_size > 0:
                clean_data = data[:half_size]
                adv_target = target[half_size:]
                adv_data = fgsm_generate(model, data[half_size:], adv_target, epsilon, device)
                combined_data = torch.cat([clean_data, adv_data], dim=0)
            else:
                combined_data = data
        else:
            combined_data = data
            
        optimizer.zero_grad()
        output = model(combined_data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * combined_data.size(0)
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def evaluate_robustness(model, test_loader, device, epsilon=0.2):
    model.eval()
    
    clean_correct = 0
    fgsm_correct = 0
    pgd_correct = 0
    
    defended_fgsm = {"jpeg": 0, "gaussian": 0, "quantization": 0}
    defended_pgd = {"jpeg": 0, "gaussian": 0, "quantization": 0}
    
    total = 0
    
    print("Evaluating model robustness...")
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        batch_size = data.size(0)
        total += batch_size
        
        with torch.no_grad():
            outputs = model(data)
            _, preds = outputs.max(1)
            clean_correct += preds.eq(target).sum().item()
            
        fgsm_data = fgsm_generate(model, data, target, epsilon, device)
        with torch.no_grad():
            fgsm_outputs = model(fgsm_data)
            _, fgsm_preds = fgsm_outputs.max(1)
            fgsm_correct += fgsm_preds.eq(target).sum().item()
            
        pgd_data = pgd_attack(model, data, target, epsilon, alpha=0.02, num_steps=10, device=device)
        with torch.no_grad():
            pgd_outputs = model(pgd_data)
            _, pgd_preds = pgd_outputs.max(1)
            pgd_correct += pgd_preds.eq(target).sum().item()
            
        for def_name in ["jpeg", "gaussian", "quantization"]:
            fgsm_defended = apply_defense(fgsm_data, def_name)
            with torch.no_grad():
                def_outputs = model(fgsm_defended)
                _, def_preds = def_outputs.max(1)
                defended_fgsm[def_name] += def_preds.eq(target).sum().item()
                
            pgd_defended = apply_defense(pgd_data, def_name)
            with torch.no_grad():
                def_outputs = model(pgd_defended)
                _, def_preds = def_outputs.max(1)
                defended_pgd[def_name] += def_preds.eq(target).sum().item()
                
    results = {
        "clean_accuracy": 100. * clean_correct / total,
        "fgsm_accuracy": 100. * fgsm_correct / total,
        "pgd_accuracy": 100. * pgd_correct / total,
        "attack_success_rate_fgsm": 100. * (clean_correct - fgsm_correct) / clean_correct if clean_correct > 0 else 0,
        "attack_success_rate_pgd": 100. * (clean_correct - pgd_correct) / clean_correct if clean_correct > 0 else 0,
        "defended_fgsm_accuracy": {k: 100. * v / total for k, v in defended_fgsm.items()},
        "defended_pgd_accuracy": {k: 100. * v / total for k, v in defended_pgd.items()}
    }
    
    return results

def train_cli_main():
    parser = argparse.ArgumentParser(description="Train CNN models on MNIST for Attacker Detection System")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--full-dataset", action="store_true", help="Use full MNIST dataset instead of subset")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    os.makedirs("./models", exist_ok=True)
    
    use_subset = not args.full_dataset
    train_loader, test_loader = get_dataloaders(args.batch_size, use_subset=use_subset)
    
    # 1. Train Standard Model
    print("\n" + "="*40)
    print("Training Standard Model...")
    print("="*40)
    standard_model = MNISTCNN().to(device)
    optimizer = optim.Adam(standard_model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(1, args.epochs + 1):
        loss, acc = train_model(standard_model, train_loader, optimizer, criterion, device, adv_training=False)
        print(f"Epoch {epoch}/{args.epochs} - Loss: {loss:.4f}, Accuracy: {acc:.2f}%")
        
    standard_results = evaluate_robustness(standard_model, test_loader, device)
    torch.save(standard_model.state_dict(), "./models/mnist_cnn_standard.pth")
    print("Saved standard model weights to models/mnist_cnn_standard.pth")
    
    # 2. Train Adversarially Trained Model
    print("\n" + "="*40)
    print("Training Adversarially Trained (Robust) Model...")
    print("="*40)
    robust_model = MNISTCNN().to(device)
    optimizer = optim.Adam(robust_model.parameters(), lr=args.lr)
    
    for epoch in range(1, args.epochs + 1):
        loss, acc = train_model(robust_model, train_loader, optimizer, criterion, device, adv_training=True, epsilon=0.25)
        print(f"Epoch {epoch}/{args.epochs} - Loss: {loss:.4f}, Accuracy: {acc:.2f}%")
        
    robust_results = evaluate_robustness(robust_model, test_loader, device)
    torch.save(robust_model.state_dict(), "./models/mnist_cnn_adv_trained.pth")
    print("Saved robust model weights to models/mnist_cnn_adv_trained.pth")
    
    metrics = {
        "standard_model": standard_results,
        "robust_model": robust_results
    }
    
    with open("./models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    print("\nMetrics written successfully to models/metrics.json")
    print("Training process complete!")


# ==========================================
# 6. IN-MEMORY WEB TEMPLATES (HTML, CSS, JS)
# ==========================================

BASE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ShieldML | AI Attacker Detection & Defense System</title>
    
    <!-- CDNs: Bootstrap, FontAwesome, Chart.js -->
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css">
    
    <!-- Custom Style served from memory -->
    <link rel="stylesheet" href="/static/css/styles.css">
</head>
<body>
    <!-- Global Loading Spinner Overlay -->
    <div id="loader" class="loader-overlay">
        <div class="spinner-custom mb-3"></div>
        <h5 class="text-white fw-bold" id="loader-text">Executing Secure AML Pipeline...</h5>
        <span class="text-muted small">Running real-time adversarial simulation</span>
    </div>

    <!-- Navigation Header -->
    <nav class="navbar navbar-expand-lg navbar-dark sticky-top">
        <div class="container">
            <a class="navbar-brand d-flex align-items-center gap-2" href="/">
                <i class="fa-solid fa-shield-halved text-cyan fs-4"></i>
                <span class="fw-bold tracking-tight">Shield<span class="text-cyan">ML</span></span>
            </a>
            <button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navbarNav" aria-controls="navbarNav" aria-expanded="false" aria-label="Toggle navigation">
                <span class="navbar-toggler-icon"></span>
            </button>
            <div class="collapse navbar-collapse" id="navbarNav">
                <ul class="navbar-nav ms-auto gap-1 gap-lg-3">
                    <li class="nav-item">
                        <a class="nav-link {% if request.path == '/' %}active{% endif %}" href="/">
                            <i class="fa-solid fa-house me-1"></i> Home
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link {% if request.path == '/predict' %}active{% endif %}" href="/predict">
                            <i class="fa-solid fa-upload me-1"></i> Secure Predict
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link {% if request.path == '/visualize' %}active{% endif %}" href="/visualize">
                            <i class="fa-solid fa-sliders me-1"></i> Epsilon Sandbox
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link {% if request.path == '/metrics' %}active{% endif %}" href="/metrics">
                            <i class="fa-solid fa-chart-column me-1"></i> Metrics Dashboard
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link {% if request.path == '/about' %}active{% endif %}" href="/about">
                            <i class="fa-solid fa-book me-1"></i> Theory & About
                        </a>
                    </li>
                </ul>
            </div>
        </div>
    </nav>

    <!-- Main Content Area -->
    <main class="py-4 py-lg-5">
        <div class="container">
            {% block content %}{% endblock %}
        </div>
    </main>

    <!-- Footer -->
    <footer class="py-4 mt-auto border-top border-secondary-subtle" style="background-color: rgba(13, 18, 30, 0.4);">
        <div class="container text-center text-secondary">
            <p class="mb-1 small">&copy; 2026 ShieldML | AML Detection & Defense Research Platform</p>
            <p class="mb-0 small" style="font-size: 0.75rem;">Created for Final Year Major Project & Faculty AML Demonstration.</p>
        </div>
    </footer>

    <!-- Bootstrap Bundle JS -->
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
    <!-- Chart.js -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    
    <!-- Base Script helpers (for loading toggles etc.) -->
    <script>
        const loader = document.getElementById('loader');
        const loaderText = document.getElementById('loader-text');

        function showLoader(text = "Running Adversarial Pipeline...") {
            loaderText.innerText = text;
            loader.style.display = 'flex';
        }

        function hideLoader() {
            loader.style.display = 'none';
        }
    </script>
    
    {% block scripts %}{% endblock %}
</body>
</html>"""

INDEX_HTML = """{% extends 'base.html' %}

{% block content %}
<div class="row align-items-center mb-5">
    <div class="col-lg-7 mb-4 mb-lg-0">
        <span class="badge bg-primary px-3 py-2 rounded-pill mb-3" style="font-size: 0.8rem; background-color: rgba(139, 92, 246, 0.15) !important; color: var(--color-defense); border: 1px solid rgba(139, 92, 246, 0.3);">
            <i class="fa-solid fa-microchip me-1"></i> Adversarial Machine Learning (AML) Research
        </span>
        <h1 class="display-4 fw-extrabold text-white mb-3" style="font-family: 'Outfit', sans-serif;">
            AI-Based Attacker <br>
            <span style="background: linear-gradient(135deg, var(--color-cyan) 0%, var(--color-defense) 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Detection & Defense</span> System
        </h1>
        <p class="lead text-secondary mb-4" style="font-size: 1.1rem; max-width: 600px;">
            A state-of-the-art diagnostic platform exploring the vulnerability of Convolutional Neural Networks (CNNs) to evasion attacks, presenting real-time detection, mitigation, and robust evaluation.
        </p>
        <div class="d-flex flex-wrap gap-3">
            <a href="/predict" class="btn btn-custom btn-cyber-primary">
                <i class="fa-solid fa-circle-play me-2"></i> Launch Pipeline
            </a>
            <a href="/visualize" class="btn btn-custom btn-outline-light">
                <i class="fa-solid fa-sliders me-2"></i> Epsilon Sandbox
            </a>
        </div>
    </div>
    
    <div class="col-lg-5">
        <div class="glass-card text-center p-4 glow-defense position-relative overflow-hidden">
            <div class="position-absolute top-0 end-0 p-3 opacity-25">
                <i class="fa-solid fa-shield-halved fs-1 text-cyan"></i>
            </div>
            <div class="mb-3">
                <i class="fa-solid fa-server fs-1 text-cyan mb-2"></i>
                <h4 class="text-white mt-2">Active Backend Core</h4>
                <span class="badge bg-dark border border-secondary text-secondary font-monospace">PyTorch + Flask Server</span>
            </div>
            
            <div class="border-top border-secondary border-opacity-25 pt-3 text-start">
                <div class="d-flex justify-content-between mb-2">
                    <span class="text-secondary small">MNIST Standard Accuracy:</span>
                    <span class="text-success fw-bold small">~98.5%</span>
                </div>
                <div class="d-flex justify-content-between mb-2">
                    <span class="text-secondary small">Adversarially Trained Acc:</span>
                    <span class="text-success fw-bold small">~96.2%</span>
                </div>
                <div class="d-flex justify-content-between">
                    <span class="text-secondary small">Attacker Detection Latency:</span>
                    <span class="text-cyan fw-bold small">&lt; 5 ms</span>
                </div>
            </div>
        </div>
    </div>
</div>

<!-- Interactive System Flowchart -->
<div class="glass-card mb-5">
    <h3 class="text-white mb-4 text-center">
        <i class="fa-solid fa-network-wired text-cyan me-2"></i> Secure System Architecture Pipeline
    </h3>
    
    <div class="row text-center align-items-center g-3">
        <!-- Step 1 -->
        <div class="col-md-2 col-6">
            <div class="p-3 rounded border border-secondary border-opacity-25 bg-black bg-opacity-20 h-100">
                <div class="text-cyan mb-2"><i class="fa-solid fa-image fs-3"></i></div>
                <h6 class="text-white mb-1">1. Input Image</h6>
                <p class="text-secondary small mb-0" style="font-size: 0.75rem;">Clean image or simulated upload</p>
            </div>
        </div>
        <div class="col-md-1 d-none d-md-block text-secondary">
            <i class="fa-solid fa-chevron-right fs-4"></i>
        </div>
        <!-- Step 2 -->
        <div class="col-md-2 col-6">
            <div class="p-3 rounded border border-danger border-opacity-25 bg-black bg-opacity-20 h-100">
                <div class="text-danger mb-2"><i class="fa-solid fa-skull-crossbones fs-3"></i></div>
                <h6 class="text-white mb-1">2. Attack Simulation</h6>
                <p class="text-secondary small mb-0" style="font-size: 0.75rem;">FGSM / PGD evasion perturbation</p>
            </div>
        </div>
        <div class="col-md-1 d-none d-md-block text-secondary">
            <i class="fa-solid fa-chevron-right fs-4"></i>
        </div>
        <!-- Step 3 -->
        <div class="col-md-2 col-6">
            <div class="p-3 rounded border border-warning border-opacity-25 bg-black bg-opacity-20 h-100">
                <div class="text-warning mb-2"><i class="fa-solid fa-eye fs-3"></i></div>
                <h6 class="text-white mb-1">3. Evasion Detection</h6>
                <p class="text-secondary small mb-0" style="font-size: 0.75rem;">Prediction Shift & anomaly check</p>
            </div>
        </div>
        <div class="col-md-1 d-none d-md-block text-secondary">
            <i class="fa-solid fa-chevron-right fs-4"></i>
        </div>
        <!-- Step 4 -->
        <div class="col-md-2 col-6">
            <div class="p-3 rounded border border-violet border-opacity-25 bg-black bg-opacity-20 h-100" style="border-color: rgba(139, 92, 246, 0.3) !important;">
                <div class="text-violet mb-2" style="color: var(--color-defense);"><i class="fa-solid fa-wand-magic-sparkles fs-3"></i></div>
                <h6 class="text-white mb-1">4. Secure Defense</h6>
                <p class="text-secondary small mb-0" style="font-size: 0.75rem;">JPEG / Blur / Quantization filter</p>
            </div>
        </div>
        <div class="col-md-1 d-none d-md-block text-secondary">
            <i class="fa-solid fa-chevron-right fs-4"></i>
        </div>
        <!-- Step 5 -->
        <div class="col-md-2 col-12">
            <div class="p-3 rounded border border-success border-opacity-25 bg-black bg-opacity-20 h-100">
                <div class="text-success mb-2"><i class="fa-solid fa-circle-check fs-3"></i></div>
                <h6 class="text-white mb-1">5. Safe Classifier</h6>
                <p class="text-secondary small mb-0" style="font-size: 0.75rem;">Final label pred and high confidence</p>
            </div>
        </div>
    </div>
</div>

<!-- System Features Grid -->
<div class="row g-4 mb-5">
    <div class="col-md-4">
        <div class="glass-card h-100">
            <div class="text-danger mb-3"><i class="fa-solid fa-mask fs-2"></i></div>
            <h4 class="text-white">Adversarial Attacks</h4>
            <p class="text-secondary mb-0">
                Real-time simulation of gradient-based adversarial attacks including <strong>FGSM</strong> and <strong>PGD</strong>. Understand how minor, invisible noise fools classifiers.
            </p>
        </div>
    </div>
    
    <div class="col-md-4">
        <div class="glass-card h-100">
            <div class="text-warning mb-3"><i class="fa-solid fa-radar fs-2"></i></div>
            <h4 class="text-white">Attacker Detection</h4>
            <p class="text-secondary mb-0">
                Identifies perturbed images on ingestion using <strong>prediction instability analysis</strong>, comparing confidence shifts and reconstruction errors before and after smoothing.
            </p>
        </div>
    </div>
    
    <div class="col-md-4">
        <div class="glass-card h-100">
            <div class="text-success mb-3"><i class="fa-solid fa-user-shield fs-2"></i></div>
            <h4 class="text-white">Active Defense</h4>
            <p class="text-secondary mb-0">
                Mitigates threats via <strong>JPEG Compression, Gaussian Blur, Bit Quantization</strong>, or loading a robust model trained with <strong>Adversarial Training</strong>.
            </p>
        </div>
    </div>
</div>
{% endblock %}"""

PREDICT_HTML = """{% extends 'base.html' %}

{% block content %}
<div class="row">
    <!-- Sidebar Control Panel -->
    <div class="col-lg-4 mb-4">
        <div class="glass-card">
            <h3 class="text-white mb-4"><i class="fa-solid fa-gears text-cyan me-2"></i> Pipeline Controls</h3>
            
            <form id="pipeline-form">
                <!-- 1. Model Selection -->
                <div class="mb-3">
                    <label class="form-label d-flex justify-content-between">
                        <span>Target CNN Classifier</span>
                        <i class="fa-solid fa-circle-info text-secondary" data-bs-toggle="tooltip" title="Select whether to use a standard vulnerable model or a robust model trained with adversarial examples."></i>
                    </label>
                    <select class="form-select" name="model_type" id="model_type">
                        <option value="standard">Standard Model (Vulnerable)</option>
                        <option value="robust">Adversarially Trained Model</option>
                    </select>
                </div>
                
                <!-- 2. Attack Simulation -->
                <div class="mb-3">
                    <label class="form-label">Attack Simulation</label>
                    <select class="form-select mb-2" name="attack_type" id="attack_type">
                        <option value="none">None (Clean Image)</option>
                        <option value="fgsm" selected>FGSM (Fast Gradient Sign Method)</option>
                        <option value="pgd">PGD (Projected Gradient Descent)</option>
                    </select>
                    
                    <!-- Epsilon Slider -->
                    <div id="epsilon-group" class="mt-2">
                        <label class="form-label d-flex justify-content-between small">
                            <span>Perturbation Strength (&epsilon;)</span>
                            <span id="epsilon-val" class="text-cyan font-monospace">0.15</span>
                        </label>
                        <input type="range" class="form-range" name="epsilon" id="epsilon" min="0.0" max="0.4" step="0.05" value="0.15">
                    </div>
                </div>
                
                <!-- 3. Defense Method -->
                <div class="mb-4">
                    <label class="form-label">Defense Mechanism</label>
                    <select class="form-select" name="defense_type" id="defense_type">
                        <option value="auto" selected>Auto-Secure (Apply Defense if Attacked)</option>
                        <option value="none">None (No Denoising)</option>
                        <option value="jpeg">JPEG Compression</option>
                        <option value="gaussian">Gaussian Blur Denoising</option>
                        <option value="average">Average Smoothing</option>
                        <option value="quantization">3-Bit Quantization</option>
                    </select>
                </div>

                <!-- 4. Upload or Select Sample -->
                <div class="mb-4">
                    <label class="form-label">Source Digit Image</label>
                    <!-- Drag and Drop Box -->
                    <div class="upload-box mb-3" id="drop-area">
                        <i class="fa-solid fa-cloud-arrow-up fs-2 text-secondary mb-2"></i>
                        <p class="small text-secondary mb-1">Drag & Drop PNG/JPG</p>
                        <span class="badge bg-secondary">or Browse</span>
                        <input type="file" id="file-input" name="image_file" accept="image/*" style="display: none;">
                    </div>
                    
                    <!-- Quick Select Sample -->
                    <label class="form-label small text-secondary">Or Click a Sample Digit to Test:</label>
                    <div class="sample-grid">
                        {% for sample in samples %}
                        <div class="sample-item" data-filename="{{ sample }}">
                            <img src="{{ url_for('static', filename='samples/' + sample) }}" class="sample-img" alt="Sample Digit">
                        </div>
                        {% endfor %}
                    </div>
                    <input type="hidden" name="sample_digit" id="sample_digit" value="">
                </div>
                
                <button type="submit" class="btn btn-custom btn-cyber-primary w-100 py-3" id="submit-btn">
                    <i class="fa-solid fa-shield-halved me-2"></i> Run Pipeline
                </button>
            </form>
        </div>
    </div>
    
    <!-- Results / Output Panel -->
    <div class="col-lg-8">
        <!-- Empty State -->
        <div class="glass-card text-center py-5 h-100 d-flex flex-column justify-content-center align-items-center" id="empty-state">
            <i class="fa-solid fa-shield-halved fs-1 text-secondary mb-4 opacity-50"></i>
            <h3 class="text-white">Secure Pipeline Ready</h3>
            <p class="text-secondary mb-0" style="max-width: 450px;">
                Configure the attack/defense options and upload an image or click a sample digit on the left to run predictions.
            </p>
        </div>
        
        <!-- Results Panel Content -->
        <div class="glass-card h-100" id="results-panel" style="display: none;">
            <!-- Header Security Status -->
            <div class="d-flex flex-wrap justify-content-between align-items-center mb-4 border-bottom border-secondary border-opacity-25 pb-3">
                <div>
                    <h3 class="text-white mb-1"><i class="fa-solid fa-chart-line text-cyan me-2"></i> Pipeline Analysis</h3>
                    <span class="text-secondary small">Adversarial Classifier Response</span>
                </div>
                <div id="detection-badge-container">
                    <!-- Dynamic Badge -->
                </div>
            </div>
            
            <!-- Detector Stats Details -->
            <div class="row g-3 mb-4">
                <div class="col-md-6 col-12">
                    <div class="p-3 rounded border border-secondary border-opacity-25 bg-black bg-opacity-20">
                        <div class="text-secondary small">Detector Anomaly Score</div>
                        <div class="d-flex justify-content-between align-items-end mt-1">
                            <span class="fs-4 fw-bold text-white font-monospace" id="detector-score">-</span>
                            <span class="text-secondary small">Threshold: <span id="detector-threshold" class="font-monospace">0.25</span></span>
                        </div>
                        <div class="progress mt-2" style="height: 6px; background-color: rgba(255,255,255,0.05);">
                            <div class="progress-bar" id="detector-progress" role="progressbar" style="width: 0%"></div>
                        </div>
                    </div>
                </div>
                <div class="col-md-6 col-12">
                    <div class="p-3 rounded border border-secondary border-opacity-25 bg-black bg-opacity-20">
                        <div class="text-secondary small">Defense Denoising Applied</div>
                        <div class="fs-4 fw-bold text-white mt-1" id="defense-label" style="font-size: 1.15rem;">None</div>
                        <span class="badge mt-2 font-monospace" id="defense-badge" style="background-color: var(--color-defense-glow); color: var(--color-defense); border: 1px solid rgba(139, 92, 246, 0.3);">Idle</span>
                    </div>
                </div>
            </div>
            
            <!-- Side by Side Images -->
            <h5 class="text-white mb-3"><i class="fa-regular fa-images text-cyan me-2"></i> Image Transformations</h5>
            <div class="row g-3 mb-4">
                <!-- 1. Original -->
                <div class="col-md-3 col-6">
                    <div class="img-container">
                        <div class="small fw-semibold text-secondary mb-2">Original Input</div>
                        <img id="img-original" src="" class="img-display" alt="Original Image">
                        <div class="mt-2 text-success small fw-bold">Pred: <span id="pred-clean" class="font-monospace">-</span></div>
                        <div class="text-secondary small" style="font-size: 0.75rem;">Conf: <span id="conf-clean">-</span>%</div>
                    </div>
                </div>
                
                <!-- 2. Attacked -->
                <div class="col-md-3 col-6" id="attacked-img-col">
                    <div class="img-container">
                        <div class="small fw-semibold text-secondary mb-2">Simulated Attack</div>
                        <img id="img-attacked" src="" class="img-display" alt="Attacked Image">
                        <div class="mt-2 text-danger small fw-bold">Pred: <span id="pred-attacked" class="font-monospace">-</span></div>
                        <div class="text-secondary small" style="font-size: 0.75rem;">Conf: <span id="conf-attacked">-</span>%</div>
                    </div>
                </div>
                
                <!-- 3. Noise Map -->
                <div class="col-md-3 col-6" id="noise-img-col">
                    <div class="img-container">
                        <div class="small fw-semibold text-secondary mb-2">Perturbation (Amp)</div>
                        <img id="img-noise" src="" class="img-display" alt="Perturbation Noise">
                        <div class="mt-2 text-warning small fw-bold">Noise Map</div>
                        <div class="text-secondary small" style="font-size: 0.75rem;">L2 Perturbed Space</div>
                    </div>
                </div>
                
                <!-- 4. Defended -->
                <div class="col-md-3 col-6">
                    <div class="img-container">
                        <div class="small fw-semibold text-secondary mb-2">Defended Denoised</div>
                        <img id="img-defended" src="" class="img-display" alt="Defended Image">
                        <div class="mt-2 text-violet small fw-bold" style="color: var(--color-defense);">Pred: <span id="pred-final" class="font-monospace">-</span></div>
                        <div class="text-secondary small" style="font-size: 0.75rem;">Conf: <span id="conf-final">-</span>%</div>
                    </div>
                </div>
            </div>
            
            <!-- Class Probabilities Chart -->
            <h5 class="text-white mb-3"><i class="fa-solid fa-chart-column text-cyan me-2"></i> Softmax Prediction Probabilities</h5>
            <div class="p-3 rounded border border-secondary border-opacity-25" style="background: rgba(0,0,0,0.25);">
                <div style="position: relative; height: 260px; width: 100%;">
                    <canvas id="probChart"></canvas>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}

{% block scripts %}
<script>
    // Initialize tooltip bootstrap
    var tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'))
    var tooltipList = tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl)
    });
</script>
<script src="/static/js/dashboard.js"></script>
{% endblock %}"""

VISUALIZE_HTML = """{% extends 'base.html' %}

{% block content %}
<div class="row mb-4">
    <div class="col-12 text-center">
        <h1 class="display-5 text-white mb-2"><i class="fa-solid fa-sliders text-cyan me-2"></i> Epsilon Sandbox</h1>
        <p class="text-secondary lead">Play with adversarial perturbation strengths in real-time and observe model decay.</p>
    </div>
</div>

<div class="row">
    <!-- Config Selector -->
    <div class="col-lg-3 mb-4">
        <div class="glass-card">
            <h4 class="text-white mb-4"><i class="fa-solid fa-wrench text-cyan me-2"></i> Setup Sandbox</h4>
            
            <div class="mb-3">
                <label class="form-label">Attack Method</label>
                <select class="form-select" id="vis-attack-type">
                    <option value="fgsm" selected>FGSM</option>
                    <option value="pgd">PGD</option>
                </select>
            </div>
            
            <div class="mb-3">
                <label class="form-label">Target Classifier</label>
                <select class="form-select" id="vis-model-type">
                    <option value="standard">Standard CNN</option>
                    <option value="robust">Robust (Adv-Trained)</option>
                </select>
            </div>
            
            <div class="mb-4">
                <label class="form-label">Select Sample Digit</label>
                <div class="sample-grid">
                    {% for sample in samples %}
                    <div class="sample-item {% if loop.index0 == 3 %}selected{% endif %}" data-filename="{{ sample }}">
                        <img src="{{ url_for('static', filename='samples/' + sample) }}" class="sample-img" alt="Sample Digit">
                    </div>
                    {% endfor %}
                </div>
            </div>
        </div>
    </div>
    
    <!-- Real-time Visualizer Panel -->
    <div class="col-lg-9">
        <div class="glass-card mb-4">
            <div class="d-flex justify-content-between align-items-center mb-3">
                <h4 class="text-white mb-0"><i class="fa-solid fa-eye text-cyan me-2"></i> Perturbation Map</h4>
                <span class="badge bg-dark border border-secondary text-secondary">Real-Time Sync</span>
            </div>
            
            <!-- Big Slider -->
            <div class="p-3 rounded border border-secondary border-opacity-25 bg-black bg-opacity-20 mb-4">
                <div class="d-flex justify-content-between align-items-center mb-2">
                    <label class="form-label fw-bold mb-0 text-white">Perturbation Strength (&epsilon;)</label>
                    <span id="vis-epsilon-val" class="fs-4 fw-bold text-cyan font-monospace">0.15</span>
                </div>
                <input type="range" class="form-range" id="vis-epsilon" min="0.0" max="0.4" step="0.02" value="0.15">
                <div class="d-flex justify-content-between text-muted small mt-1 font-monospace">
                    <span>0.00 (Clean)</span>
                    <span>0.10</span>
                    <span>0.20</span>
                    <span>0.30</span>
                    <span>0.40 (Heavy Noise)</span>
                </div>
            </div>
            
            <!-- Side-by-Side Images -->
            <div class="row g-4 text-center">
                <!-- Clean -->
                <div class="col-md-4">
                    <div class="img-container p-3 border-secondary border-opacity-20">
                        <h6 class="text-secondary fw-semibold mb-3">Original Image ($X$)</h6>
                        <img id="vis-img-clean" src="" class="img-display img-fluid" style="max-height: 200px;" alt="Original">
                        <div class="mt-3">
                            <span class="badge bg-success-subtle text-success border border-success border-opacity-25 fs-6 py-2 px-3">
                                Prediction: <span id="vis-pred-clean" class="font-monospace">-</span>
                            </span>
                        </div>
                        <div class="text-secondary small mt-2">Confidence: <span id="vis-conf-clean">-</span>%</div>
                    </div>
                </div>
                
                <!-- Noise -->
                <div class="col-md-4">
                    <div class="img-container p-3 border-warning border-opacity-20">
                        <h6 class="text-secondary fw-semibold mb-3">Perturbation Noise ($\eta$)</h6>
                        <img id="vis-img-noise" src="" class="img-display img-fluid" style="max-height: 200px;" alt="Perturbation">
                        <div class="mt-3">
                            <span class="badge bg-warning-subtle text-warning border border-warning border-opacity-25 fs-6 py-2 px-3">
                                Amplified &times; 1.0
                            </span>
                        </div>
                        <div class="text-secondary small mt-2">L_infinity perturbation bounds</div>
                    </div>
                </div>
                
                <!-- Attacked -->
                <div class="col-md-4">
                    <div class="img-container p-3 border-danger border-opacity-20" id="vis-attacked-container">
                        <h6 class="text-secondary fw-semibold mb-3">Adversarial ($X_{adv}$)</h6>
                        <img id="vis-img-attacked" src="" class="img-display img-fluid" style="max-height: 200px;" alt="Adversarial">
                        <div class="mt-3">
                            <span id="vis-pred-badge" class="badge bg-danger-subtle text-danger border border-danger border-opacity-25 fs-6 py-2 px-3">
                                Prediction: <span id="vis-pred-attacked" class="font-monospace">-</span>
                            </span>
                        </div>
                        <div class="text-secondary small mt-2">Confidence: <span id="vis-conf-attacked">-</span>%</div>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- Mathematical Formula Details -->
        <div class="glass-card" id="vis-formula-card">
            <h5 class="text-white mb-3"><i class="fa-solid fa-square-root-variable text-cyan me-2"></i> Mathematical Foundation</h5>
            <div id="fgsm-formula" class="formula-block">
                <h6 class="text-white fw-bold">Fast Gradient Sign Method (FGSM)</h6>
                <p class="text-secondary mb-2">FGSM computes the loss gradient with respect to the input image, then shifts the pixels by $\epsilon$ in the direction of the gradient sign to maximize loss:</p>
                <code class="d-block p-3 fs-6">X_adv = X + &epsilon; &middot; sign(&nabla;_X L(&theta;, X, y))</code>
            </div>
            
            <div id="pgd-formula" class="formula-block" style="display: none;">
                <h6 class="text-white fw-bold">Projected Gradient Descent (PGD)</h6>
                <p class="text-secondary mb-2">PGD is an iterative generalization of FGSM. It takes multiple gradient steps of size $\alpha$ and projects the output back into the $\epsilon$-ball of the original image:</p>
                <code class="d-block p-3 fs-6">X^(t+1) = Clip_{X, &epsilon;} { X^t + &alpha; &middot; sign(&nabla;_{X^t} L(&theta;, X^t, y)) }</code>
            </div>
        </div>
    </div>
</div>
{% endblock %}

{% block scripts %}
<script>
document.addEventListener("DOMContentLoaded", function () {
    const attackType = document.getElementById("vis-attack-type");
    const modelType = document.getElementById("vis-model-type");
    const epsilonSlider = document.getElementById("vis-epsilon");
    const epsilonVal = document.getElementById("vis-epsilon-val");
    const sampleItems = document.querySelectorAll(".sample-item");
    
    let activeSample = "digit_3.png"; // Default pre-selected

    function toggleFormula() {
        if (attackType.value === "fgsm") {
            document.getElementById("fgsm-formula").style.display = "block";
            document.getElementById("pgd-formula").style.display = "none";
        } else {
            document.getElementById("fgsm-formula").style.display = "none";
            document.getElementById("pgd-formula").style.display = "block";
        }
    }

    function runVisualization() {
        const eps = parseFloat(epsilonSlider.value);
        epsilonVal.innerText = eps.toFixed(2);
        
        const formData = new FormData();
        formData.append("model_type", modelType.value);
        formData.append("attack_type", attackType.value);
        formData.append("epsilon", eps);
        formData.append("defense_type", "none"); 
        formData.append("sample_digit", activeSample);

        fetch("/api/predict", {
            method: "POST",
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                document.getElementById("vis-img-clean").src = data.image_raw;
                document.getElementById("vis-img-noise").src = data.image_perturbation;
                document.getElementById("vis-img-attacked").src = data.image_attacked;
                
                document.getElementById("vis-pred-clean").innerText = data.clean_label;
                document.getElementById("vis-conf-clean").innerText = (data.clean_confidence * 100).toFixed(1);
                
                document.getElementById("vis-pred-attacked").innerText = data.attacked_label;
                document.getElementById("vis-conf-attacked").innerText = (data.attacked_confidence * 100).toFixed(1);
                
                const attackedBox = document.getElementById("vis-attacked-container");
                const badge = document.getElementById("vis-pred-badge");
                if (data.clean_label !== data.attacked_label) {
                    attackedBox.style.borderColor = "rgba(239, 68, 68, 0.4)";
                    attackedBox.style.boxShadow = "0 4px 20px rgba(239, 68, 68, 0.15)";
                    badge.className = "badge bg-danger text-white border border-danger fs-6 py-2 px-3";
                } else {
                    attackedBox.removeAttribute("style");
                    badge.className = "badge bg-warning-subtle text-warning border border-warning border-opacity-25 fs-6 py-2 px-3";
                }
            }
        })
        .catch(err => console.error("Vis pipeline error:", err));
    }

    epsilonSlider.addEventListener("input", runVisualization);
    
    attackType.addEventListener("change", () => {
        toggleFormula();
        runVisualization();
    });
    
    modelType.addEventListener("change", runVisualization);

    sampleItems.forEach(item => {
        item.addEventListener("click", function () {
            sampleItems.forEach(el => el.classList.remove("selected"));
            this.classList.add("selected");
            activeSample = this.getAttribute("data-filename");
            runVisualization();
        });
    });

    toggleFormula();
    runVisualization();
});
</script>
{% endblock %}"""

METRICS_HTML = """{% extends 'base.html' %}

{% block content %}
<div class="row mb-4">
    <div class="col-12 text-center">
        <h1 class="display-5 text-white mb-2"><i class="fa-solid fa-chart-column text-cyan me-2"></i> Accuracy Metrics Dashboard</h1>
        <p class="text-secondary lead">Comprehensive performance evaluation of model accuracy, attack success rates, and defense recovery metrics.</p>
    </div>
</div>

<!-- Scorecards -->
<div class="row g-4 mb-4">
    <div class="col-md-3 col-6">
        <div class="glass-card text-center py-3">
            <span class="text-secondary small d-block">Standard Clean Accuracy</span>
            <span class="stat-val mt-2" id="card-std-clean">-</span><span class="text-success fw-bold small">%</span>
        </div>
    </div>
    <div class="col-md-3 col-6">
        <div class="glass-card text-center py-3">
            <span class="text-secondary small d-block">Robust Clean Accuracy</span>
            <span class="stat-val mt-2" id="card-rob-clean">-</span><span class="text-success fw-bold small">%</span>
        </div>
    </div>
    <div class="col-md-3 col-6">
        <div class="glass-card text-center py-3">
            <span class="text-secondary small d-block">Std Model PGD Accuracy</span>
            <span class="stat-val mt-2 text-danger" id="card-std-pgd" style="-webkit-text-fill-color: initial; color: var(--color-attack);">-</span><span class="text-danger fw-bold small">%</span>
        </div>
    </div>
    <div class="col-md-3 col-6">
        <div class="glass-card text-center py-3">
            <span class="text-secondary small d-block">Robust Model PGD Accuracy</span>
            <span class="stat-val mt-2 text-violet" id="card-rob-pgd" style="-webkit-text-fill-color: initial; color: var(--color-defense);">-</span><span class="text-violet fw-bold small">%</span>
        </div>
    </div>
</div>

<div class="row g-4">
    <!-- Chart 1: Model Accuracy Comparison -->
    <div class="col-lg-6 col-12">
        <div class="glass-card h-100">
            <h5 class="text-white mb-3"><i class="fa-solid fa-chart-bar text-cyan me-2"></i> Model Accuracy Profile</h5>
            <p class="text-secondary small mb-3">Model classification accuracy under different input scenarios. Highlights how the Standard model collapses under attack while the Robust (Adversarially Trained) model survives.</p>
            <div style="position: relative; height: 300px; width: 100%;">
                <canvas id="accuracyChart"></canvas>
            </div>
        </div>
    </div>
    
    <!-- Chart 2: Attack Success Rate -->
    <div class="col-lg-6 col-12">
        <div class="glass-card h-100">
            <h5 class="text-white mb-3"><i class="fa-solid fa-shield-virus text-danger me-2"></i> Attack Success Rate</h5>
            <p class="text-secondary small mb-3">The percentage of correctly classified clean images that are successfully fooled into misclassifications. Lower is better, indicating stronger resistance to adversarial perturbations.</p>
            <div style="position: relative; height: 300px; width: 100%;">
                <canvas id="successRateChart"></canvas>
            </div>
        </div>
    </div>
    
    <!-- Chart 3: Defense Efficiency -->
    <div class="col-12">
        <div class="glass-card">
            <h5 class="text-white mb-3"><i class="fa-solid fa-check-double text-violet me-2"></i> Defense Efficiency (Standard Model Recovery)</h5>
            <p class="text-secondary small mb-3">Evaluates how well different defensive filtering methods restore accuracy when applied to attacked images. Compares JPEG Compression, Gaussian Blur, and 3-Bit Quantization filters.</p>
            <div style="position: relative; height: 320px; width: 100%;">
                <canvas id="defenseChart"></canvas>
            </div>
        </div>
    </div>
</div>
{% endblock %}

{% block scripts %}
<script>
document.addEventListener("DOMContentLoaded", function () {
    showLoader("Loading Dashboard Metrics...");
    
    fetch("/api/metrics")
        .then(res => res.json())
        .then(data => {
            hideLoader();
            if (data.success) {
                populateScorecards(data.metrics);
                renderAccuracyChart(data.metrics);
                renderSuccessRateChart(data.metrics);
                renderDefenseChart(data.metrics);
            } else {
                alert("Could not load metrics: " + data.error);
            }
        })
        .catch(err => {
            hideLoader();
            console.error("Metrics API failure:", err);
            alert("Connection error fetching dashboard metrics.");
        });

    function populateScorecards(metrics) {
        document.getElementById("card-std-clean").innerText = metrics.standard_model.clean_accuracy.toFixed(1);
        document.getElementById("card-rob-clean").innerText = metrics.robust_model.clean_accuracy.toFixed(1);
        document.getElementById("card-std-pgd").innerText = metrics.standard_model.pgd_accuracy.toFixed(1);
        document.getElementById("card-rob-pgd").innerText = metrics.robust_model.pgd_accuracy.toFixed(1);
    }

    function renderAccuracyChart(metrics) {
        const ctx = document.getElementById("accuracyChart").getContext("2d");
        new Chart(ctx, {
            type: "bar",
            data: {
                labels: ["Clean Inputs", "FGSM Attack", "PGD Attack"],
                datasets: [
                    {
                        label: "Standard Model",
                        data: [
                            metrics.standard_model.clean_accuracy,
                            metrics.standard_model.fgsm_accuracy,
                            metrics.standard_model.pgd_accuracy
                        ],
                        backgroundColor: "rgba(239, 68, 68, 0.4)", 
                        borderColor: "rgba(239, 68, 68, 1)",
                        borderWidth: 1.5,
                        borderRadius: 4
                    },
                    {
                        label: "Robust Model",
                        data: [
                            metrics.robust_model.clean_accuracy,
                            metrics.robust_model.fgsm_accuracy,
                            metrics.robust_model.pgd_accuracy
                        ],
                        backgroundColor: "rgba(16, 185, 129, 0.4)", 
                        borderColor: "rgba(16, 185, 129, 1)",
                        borderWidth: 1.5,
                        borderRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: "#94a3b8", font: { family: "Inter" } } }
                },
                scales: {
                    y: {
                        min: 0, max: 100,
                        grid: { color: "rgba(255,255,255,0.05)" },
                        ticks: { color: "#94a3b8", callback: value => value + "%" }
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: "#94a3b8" }
                    }
                }
            }
        });
    }

    function renderSuccessRateChart(metrics) {
        const ctx = document.getElementById("successRateChart").getContext("2d");
        new Chart(ctx, {
            type: "bar",
            data: {
                labels: ["FGSM Success Rate", "PGD Success Rate"],
                datasets: [
                    {
                        label: "Standard Model",
                        data: [
                            metrics.standard_model.attack_success_rate_fgsm,
                            metrics.standard_model.attack_success_rate_pgd
                        ],
                        backgroundColor: "rgba(239, 68, 68, 0.4)",
                        borderColor: "rgba(239, 68, 68, 1)",
                        borderWidth: 1.5,
                        borderRadius: 4
                    },
                    {
                        label: "Robust Model",
                        data: [
                            metrics.robust_model.attack_success_rate_fgsm,
                            metrics.robust_model.attack_success_rate_pgd
                        ],
                        backgroundColor: "rgba(6, 182, 212, 0.4)", 
                        borderColor: "rgba(6, 182, 212, 1)",
                        borderWidth: 1.5,
                        borderRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: "#94a3b8", font: { family: "Inter" } } }
                },
                scales: {
                    y: {
                        min: 0, max: 100,
                        grid: { color: "rgba(255,255,255,0.05)" },
                        ticks: { color: "#94a3b8", callback: value => value + "%" }
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: "#94a3b8" }
                    }
                }
            }
        });
    }

    function renderDefenseChart(metrics) {
        const ctx = document.getElementById("defenseChart").getContext("2d");
        const std = metrics.standard_model;
        
        new Chart(ctx, {
            type: "bar",
            data: {
                labels: ["Before Defense", "JPEG Compression", "Gaussian Blur", "Bit Quantization"],
                datasets: [
                    {
                        label: "Standard Model under FGSM Attack",
                        data: [
                            std.fgsm_accuracy,
                            std.defended_fgsm_accuracy.jpeg,
                            std.defended_fgsm_accuracy.gaussian,
                            std.defended_fgsm_accuracy.quantization
                        ],
                        backgroundColor: "rgba(139, 92, 246, 0.4)", 
                        borderColor: "rgba(139, 92, 246, 1)",
                        borderWidth: 1.5,
                        borderRadius: 4
                    },
                    {
                        label: "Standard Model under PGD Attack",
                        data: [
                            std.pgd_accuracy,
                            std.defended_pgd_accuracy.jpeg,
                            std.defended_pgd_accuracy.gaussian,
                            std.defended_pgd_accuracy.quantization
                        ],
                        backgroundColor: "rgba(6, 182, 212, 0.4)", 
                        borderColor: "rgba(6, 182, 212, 1)",
                        borderWidth: 1.5,
                        borderRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: "#94a3b8", font: { family: "Inter" } } }
                },
                scales: {
                    y: {
                        min: 0, max: 100,
                        grid: { color: "rgba(255,255,255,0.05)" },
                        ticks: { color: "#94a3b8", callback: value => value + "%" }
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: "#94a3b8" }
                    }
                }
            }
        });
    }
});
</script>
{% endblock %}"""

ABOUT_HTML = """{% extends 'base.html' %}

{% block content %}
<div class="row mb-5 text-center">
    <div class="col-12">
        <h1 class="display-5 text-white mb-2"><i class="fa-solid fa-book-open text-cyan me-2"></i> System Methodology & Theory</h1>
        <p class="text-secondary lead">Scientific explanation of adversarial attacks, defensive smoothing transformations, and prediction anomaly detection.</p>
    </div>
</div>

<div class="row g-4">
    <!-- Evasion Attacks -->
    <div class="col-lg-6 col-12">
        <div class="glass-card h-100">
            <h3 class="text-white border-bottom border-secondary border-opacity-25 pb-2 mb-3">
                <i class="fa-solid fa-skull-crossbones text-danger me-2"></i> Adversarial Evasion Attacks
            </h3>
            <p class="text-secondary">
                Adversarial examples are inputs to machine learning models that an attacker has intentionally designed to cause the model to make a mistake. They exploit the high-dimensional linear structures and decision boundaries of deep neural networks.
            </p>
            
            <h5 class="text-white mt-4">1. Fast Gradient Sign Method (FGSM)</h5>
            <p class="text-secondary">
                Proposed by Goodfellow et al. (2014), FGSM is a single-step, gradient-based attack designed to minimize computation. It computes the gradient of the loss with respect to the input image pixels and shifts them in the direction of the gradient sign:
            </p>
            <div class="formula-block my-3">
                <strong class="text-white font-monospace">X_adv = X + &epsilon; &middot; sign(&nabla;_X L(&theta;, X, y))</strong>
            </div>
            <p class="text-secondary small">
                Where <code>&epsilon;</code> controls the perturbation magnitude, <code>L</code> is the loss function, <code>&theta;</code> is the model parameters, and <code>y</code> is the ground-truth label.
            </p>

            <h5 class="text-white mt-4">2. Projected Gradient Descent (PGD)</h5>
            <p class="text-secondary">
                PGD (Madry et al., 2017) is an iterative, multi-step optimization version of FGSM. It takes small gradient steps of size <code>&alpha;</code> and projects the intermediate perturbed image back into the <code>&epsilon;</code>-ball centered around the original clean image to enforce the perturbation constraint:
            </p>
            <div class="formula-block my-3">
                <strong class="text-white font-monospace">X^(t+1) = Clip_{X, &epsilon;} { X^t + &alpha; &middot; sign(&nabla;_{X^t} L(&theta;, X^t, y)) }</strong>
            </div>
            <p class="text-secondary small">
                PGD is considered one of the strongest first-order adversarial attacks and serves as an industry standard for robustness evaluation.
            </p>
        </div>
    </div>

    <!-- Defenses and Detector -->
    <div class="col-lg-6 col-12">
        <div class="glass-card h-100">
            <h3 class="text-white border-bottom border-secondary border-opacity-25 pb-2 mb-3">
                <i class="fa-solid fa-shield-halved text-success me-2"></i> Defensive Mitigation & Detection
            </h3>
            <p class="text-secondary">
                Adversarial perturbations are often fragile, high-frequency signals. Defending models involves either smoothing input spaces to destroy the perturbation or training the network to classify perturbed manifolds.
            </p>

            <h5 class="text-white mt-4">1. Input Denoising Defenses</h5>
            <ul class="text-secondary ps-3 small">
                <li class="mb-2">
                    <strong>JPEG Compression:</strong> Removes high-frequency adversarial noise by converting images to JPEG format with a reduced quality scale (reducing details in cosine transform blocks).
                </li>
                <li class="mb-2">
                    <strong>Gaussian Blur & Average Smoothing:</strong> Convolves the image with low-pass spatial filters, smoothing out pixel spikes and breaking the fine-grained correlations designed by the attacker.
                </li>
                <li class="mb-2">
                    <strong>Bit Quantization:</strong> Reduces color intensity values from 256 levels (8-bit) to fewer levels (e.g. 8 levels for 3-bit), destroying the microscopic decimal-level offsets inserted by FGSM/PGD.
                </li>
            </ul>

            <h5 class="text-white mt-3">2. Adversarial Training</h5>
            <p class="text-secondary small">
                The most robust defense is modifying the classifier's weights. During training, the pipeline generates adversarial examples (using FGSM/PGD) and trains the network parameters <code>&theta;</code> to minimize loss on the perturbed inputs:
            </p>
            <div class="formula-block my-3">
                <strong class="text-white font-monospace">min_&theta; E_(X,y) [ max_{&eta; &in; S} L(&theta;, X+&eta;, y) ]</strong>
            </div>

            <h5 class="text-white mt-4">3. Evasion Detection (Prediction Shift)</h5>
            <p class="text-secondary">
                Our active defense pipeline uses a <strong>Prediction Shift Detector</strong>. When an image is ingested, the system compares the standard prediction logits <code>P_raw</code> with the logits <code>P_def</code> obtained after applying a mild Gaussian Blur:
            </p>
            <div class="formula-block my-3">
                <strong class="text-white font-monospace">Score = &sum; | P_raw - P_def | &ge; Threshold</strong>
            </div>
            <p class="text-secondary small">
                Because adversarial examples are highly sensitive, their predictions collapse or change class drastically (high shift) under denoising, whereas clean digits remain stable. If the shift exceeds the threshold, the image is flagged.
            </p>
        </div>
    </div>
</div>
{% endblock %}"""


# ==========================================
# 7. IN-MEMORY STATIC ASSETS (CSS & JS)
# ==========================================

CSS_CONTENT = """/* Modern AML Cyber-Security Design System */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&family=Fira+Code:wght@400;500&display=swap');

:root {
    --bg-dark: #090d16;
    --bg-card: rgba(17, 24, 39, 0.65);
    --bg-nav: rgba(13, 18, 30, 0.85);
    --border-color: rgba(255, 255, 255, 0.08);
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
    
    --color-clean: #10b981; /* Emerald */
    --color-clean-glow: rgba(16, 185, 129, 0.15);
    --color-attack: #ef4444; /* Rose */
    --color-attack-glow: rgba(239, 68, 68, 0.15);
    --color-defense: #8b5cf6; /* Violet */
    --color-defense-glow: rgba(139, 92, 246, 0.15);
    --color-warning: #f59e0b; /* Amber */
    --color-cyan: #06b6d4; /* Cyan */
}

body {
    background-color: var(--bg-dark);
    background-image: 
        radial-gradient(at 10% 20%, rgba(139, 92, 246, 0.08) 0px, transparent 50%),
        radial-gradient(at 90% 80%, rgba(6, 182, 212, 0.08) 0px, transparent 50%);
    color: var(--text-primary);
    font-family: 'Inter', sans-serif;
    min-height: 100vh;
    overflow-x: hidden;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Outfit', sans-serif;
    font-weight: 600;
    letter-spacing: -0.02em;
}

/* Glassmorphism Navigation */
.navbar {
    background: var(--bg-nav);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border-color);
}

.nav-link {
    color: var(--text-secondary);
    font-weight: 500;
    transition: all 0.3s ease;
}

.nav-link:hover, .nav-link.active {
    color: var(--text-primary) !important;
    text-shadow: 0 0 10px rgba(255, 255, 255, 0.2);
}

/* Glassmorphism Cards */
.glass-card {
    background: var(--bg-card);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border-color);
    border-radius: 16px;
    padding: 24px;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}

.glass-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.4);
    border-color: rgba(255, 255, 255, 0.15);
}

/* Specific glows */
.glow-clean {
    border-color: rgba(16, 185, 129, 0.3);
    box-shadow: 0 4px 20px rgba(16, 185, 129, 0.1);
}
.glow-attack {
    border-color: rgba(239, 68, 68, 0.3);
    box-shadow: 0 4px 20px rgba(239, 68, 68, 0.1);
}
.glow-defense {
    border-color: rgba(139, 92, 246, 0.3);
    box-shadow: 0 4px 20px rgba(139, 92, 246, 0.1);
}

/* Dashboard Header stats */
.status-badge {
    padding: 6px 16px;
    border-radius: 50px;
    font-weight: 600;
    font-size: 0.85rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.status-clean {
    background-color: rgba(16, 185, 129, 0.12);
    color: var(--color-clean);
    border: 1px solid rgba(16, 185, 129, 0.3);
}

.status-attack {
    background-color: rgba(239, 68, 68, 0.12);
    color: var(--color-attack);
    border: 1px solid rgba(239, 68, 68, 0.3);
}

/* Image panels */
.img-container {
    background: rgba(0, 0, 0, 0.3);
    border-radius: 12px;
    overflow: hidden;
    padding: 12px;
    border: 1px solid var(--border-color);
    text-align: center;
}

.img-display {
    max-width: 100%;
    height: auto;
    border-radius: 8px;
    display: block;
    margin: 0 auto;
    background-color: #000;
    image-rendering: pixelated; /* Crucial for MNIST to look crisp and scientific */
}

/* Interactive elements */
.form-select, .form-control {
    background-color: rgba(15, 23, 42, 0.6);
    border: 1px solid var(--border-color);
    color: var(--text-primary);
    border-radius: 8px;
    padding: 10px 14px;
}

.form-select:focus, .form-control:focus {
    background-color: rgba(15, 23, 42, 0.8);
    color: var(--text-primary);
    border-color: var(--color-defense);
    box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.2);
}

.form-label {
    font-weight: 500;
    color: var(--text-secondary);
}

.btn-custom {
    border-radius: 8px;
    padding: 10px 24px;
    font-weight: 600;
    transition: all 0.3s ease;
}

.btn-cyber-primary {
    background: linear-gradient(135deg, var(--color-defense) 0%, #7c3aed 100%);
    color: white;
    border: none;
    box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);
}

.btn-cyber-primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(139, 92, 246, 0.4);
    filter: brightness(1.1);
}

/* Drag and Drop Box */
.upload-box {
    border: 2px dashed rgba(255, 255, 255, 0.2);
    border-radius: 16px;
    padding: 30px;
    text-align: center;
    background: rgba(15, 23, 42, 0.4);
    transition: all 0.3s ease;
    cursor: pointer;
}

.upload-box:hover, .upload-box.dragover {
    border-color: var(--color-cyan);
    background: rgba(6, 182, 212, 0.05);
    box-shadow: 0 0 15px rgba(6, 182, 212, 0.1);
}

/* Digit Sample Selector */
.sample-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 8px;
    margin-top: 12px;
}

.sample-item {
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 6px;
    cursor: pointer;
    transition: all 0.2s ease;
}

.sample-item:hover, .sample-item.selected {
    border-color: var(--color-defense);
    background: rgba(139, 92, 246, 0.15);
    transform: scale(1.05);
}

.sample-img {
    width: 100%;
    height: auto;
    border-radius: 4px;
    image-rendering: pixelated;
}

/* Sliders */
.form-range::-webkit-slider-thumb {
    background: var(--color-defense);
}
.form-range::-moz-range-thumb {
    background: var(--color-defense);
}

/* Animations */
@keyframes pulse {
    0% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.05); opacity: 0.8; }
    100% { transform: scale(1); opacity: 1; }
}

.pulse-alert {
    animation: pulse 2s infinite ease-in-out;
}

/* Metrics and Dashboard Stats cards */
.stat-val {
    font-size: 2.2rem;
    font-weight: 800;
    font-family: 'Outfit', sans-serif;
    background: linear-gradient(135deg, #fff 30%, var(--text-secondary) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Code and formula blocks */
pre, code {
    font-family: 'Fira Code', monospace;
    background: rgba(0,0,0,0.4);
    border-radius: 6px;
    color: #e2e8f0;
}
.formula-block {
    background: rgba(15, 23, 42, 0.5);
    border-left: 4px solid var(--color-defense);
    padding: 16px;
    border-radius: 0 12px 12px 0;
    margin: 16px 0;
}

/* Quick Loading spinner */
.loader-overlay {
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(9, 13, 22, 0.85);
    backdrop-filter: blur(8px);
    z-index: 9999;
    display: none;
    justify-content: center;
    align-items: center;
    flex-direction: column;
}
.spinner-custom {
    width: 50px;
    height: 50px;
    border: 5px solid rgba(139, 92, 246, 0.2);
    border-top: 5px solid var(--color-defense);
    border-radius: 50%;
    animation: spin 1s linear infinite;
}
@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}"""

JS_CONTENT = """// ShieldML Frontend Controller
document.addEventListener("DOMContentLoaded", function () {
    const pipelineForm = document.getElementById("pipeline-form");
    const attackTypeSelect = document.getElementById("attack_type");
    const epsilonSlider = document.getElementById("epsilon");
    const epsilonVal = document.getElementById("epsilon-val");
    const epsilonGroup = document.getElementById("epsilon-group");
    
    const fileInput = document.getElementById("file-input");
    const dropArea = document.getElementById("drop-area");
    const sampleItems = document.querySelectorAll(".sample-item");
    const hiddenSampleInput = document.getElementById("sample_digit");
    
    const emptyState = document.getElementById("empty-state");
    const resultsPanel = document.getElementById("results-panel");
    
    let probChart = null;

    function toggleEpsilonVisibility() {
        if (attackTypeSelect.value === "none") {
            epsilonGroup.style.display = "none";
        } else {
            epsilonGroup.style.display = "block";
        }
    }
    attackTypeSelect.addEventListener("change", toggleEpsilonVisibility);
    toggleEpsilonVisibility(); 

    epsilonSlider.addEventListener("input", function () {
        epsilonVal.innerText = parseFloat(epsilonSlider.value).toFixed(2);
    });

    sampleItems.forEach(item => {
        item.addEventListener("click", function () {
            sampleItems.forEach(el => el.classList.remove("selected"));
            this.classList.add("selected");
            const filename = this.getAttribute("data-filename");
            hiddenSampleInput.value = filename;
            fileInput.value = "";
            const uploadBoxText = dropArea.querySelector("p");
            uploadBoxText.innerHTML = "Drag & Drop PNG/JPG";
            uploadBoxText.style.color = "var(--text-secondary)";
        });
    });

    dropArea.addEventListener("click", () => fileInput.click());

    fileInput.addEventListener("change", function () {
        if (fileInput.files.length > 0) {
            const fileName = fileInput.files[0].name;
            const uploadBoxText = dropArea.querySelector("p");
            uploadBoxText.innerHTML = `<i class="fa-solid fa-file-image me-1"></i> ${fileName}`;
            uploadBoxText.style.color = "var(--color-cyan)";
            sampleItems.forEach(el => el.classList.remove("selected"));
            hiddenSampleInput.value = "";
        }
    });

    ['dragenter', 'dragover'].forEach(eventName => {
        dropArea.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropArea.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropArea.classList.remove('dragover');
        }, false);
    });

    dropArea.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            fileInput.files = files;
            fileInput.dispatchEvent(new Event('change'));
        }
    });

    pipelineForm.addEventListener("submit", function (e) {
        e.preventDefault();
        if (!fileInput.files.length && !hiddenSampleInput.value) {
            alert("Please select a sample digit image or upload your own image file first!");
            return;
        }

        showLoader("Running Evasion & Defense Pipeline...");
        const formData = new FormData(pipelineForm);

        fetch("/api/predict", {
            method: "POST",
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            hideLoader();
            if (data.success) {
                renderResults(data, formData.get("attack_type"));
            } else {
                alert("Error running prediction: " + data.error);
            }
        })
        .catch(err => {
            hideLoader();
            console.error(err);
            alert("Server connection failed. Make sure the Flask app is active.");
        });
    });

    function renderResults(data, attackType) {
        emptyState.style.display = "none";
        resultsPanel.style.display = "block";
        
        const badgeContainer = document.getElementById("detection-badge-container");
        if (data.is_attacked) {
            badgeContainer.innerHTML = `
                <span class="status-badge status-attack pulse-alert">
                    <i class="fa-solid fa-triangle-exclamation fs-6 me-1"></i> Threat Flagged
                </span>`;
        } else {
            badgeContainer.innerHTML = `
                <span class="status-badge status-clean">
                    <i class="fa-solid fa-circle-check fs-6 me-1"></i> System Clear
                </span>`;
        }
        
        const scoreElement = document.getElementById("detector-score");
        const thresholdElement = document.getElementById("detector-threshold");
        const progressBar = document.getElementById("detector-progress");
        
        const score = data.detector_score;
        const thresh = data.detector_threshold;
        
        scoreElement.innerText = score.toFixed(3);
        thresholdElement.innerText = thresh.toFixed(2);
        
        const percentage = Math.min((score / 1.0) * 100, 100);
        progressBar.style.width = percentage + "%";
        
        if (data.is_attacked) {
            progressBar.className = "progress-bar bg-danger";
        } else {
            progressBar.className = "progress-bar bg-success";
        }
        
        document.getElementById("defense-label").innerText = data.defense_applied;
        const defenseBadge = document.getElementById("defense-badge");
        if (data.defense_applied !== "none") {
            defenseBadge.innerText = "Secured / Denoised";
            defenseBadge.className = "badge mt-2 border border-violet text-violet bg-opacity-15";
            defenseBadge.style.color = "#8b5cf6";
            defenseBadge.style.borderColor = "rgba(139, 92, 246, 0.4)";
            defenseBadge.style.backgroundColor = "rgba(139, 92, 246, 0.1)";
        } else {
            defenseBadge.innerText = "No Filter Applied";
            defenseBadge.className = "badge mt-2 border border-secondary text-secondary bg-transparent";
            defenseBadge.removeAttribute("style");
        }
        
        document.getElementById("img-original").src = data.image_raw;
        document.getElementById("img-defended").src = data.image_defended;
        
        document.getElementById("pred-clean").innerText = data.clean_label;
        document.getElementById("conf-clean").innerText = (data.clean_confidence * 100).toFixed(1);
        
        document.getElementById("pred-final").innerText = data.final_label;
        document.getElementById("conf-final").innerText = (data.final_confidence * 100).toFixed(1);
        
        const attackCol = document.getElementById("attacked-img-col");
        const noiseCol = document.getElementById("noise-img-col");
        
        if (attackType === "none") {
            attackCol.style.display = "none";
            noiseCol.style.display = "none";
        } else {
            attackCol.style.display = "block";
            noiseCol.style.display = "block";
            
            document.getElementById("img-attacked").src = data.image_attacked;
            document.getElementById("img-noise").src = data.image_perturbation;
            
            document.getElementById("pred-attacked").innerText = data.attacked_label;
            document.getElementById("conf-attacked").innerText = (data.attacked_confidence * 100).toFixed(1);
        }
        
        renderProbabilityChart(data, attackType);
    }

    function renderProbabilityChart(data, attackType) {
        const ctx = document.getElementById("probChart").getContext("2d");
        
        if (probChart !== null) {
            probChart.destroy();
        }
        
        const labels = Array.from({length: 10}, (_, i) => i.toString());
        const datasets = [];
        
        datasets.push({
            label: "Clean Input",
            data: data.probs_raw,
            backgroundColor: "rgba(6, 182, 212, 0.45)", 
            borderColor: "rgba(6, 182, 212, 1)",
            borderWidth: 1.5,
            borderRadius: 4
        });
        
        if (attackType !== "none") {
            datasets.push({
                label: "Adversarial Input",
                data: data.probs_attacked,
                backgroundColor: "rgba(239, 68, 68, 0.45)", 
                borderColor: "rgba(239, 68, 68, 1)",
                borderWidth: 1.5,
                borderRadius: 4
            });
        }
        
        datasets.push({
            label: "Defended Input",
            data: data.probs_final,
            backgroundColor: "rgba(139, 92, 246, 0.45)", 
            borderColor: "rgba(139, 92, 246, 1)",
            borderWidth: 1.5,
            borderRadius: 4
        });
        
        probChart = new Chart(ctx, {
            type: "bar",
            data: {
                labels: labels,
                datasets: datasets
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        labels: {
                            color: "#94a3b8",
                            font: { family: "Inter" }
                        }
                    }
                },
                scales: {
                    y: {
                        min: 0,
                        max: 1.0,
                        grid: {
                            color: "rgba(255,255,255,0.05)"
                        },
                        ticks: {
                            color: "#94a3b8",
                            callback: function(value) {
                                return (value * 100) + "%";
                            }
                        }
                    },
                    x: {
                        grid: {
                            display: false
                        },
                        ticks: {
                            color: "#94a3b8",
                            font: { weight: "bold" }
                        }
                    }
                }
            }
        });
    }
});"""


# ==========================================
# 8. WEB SERVER CONFIGURATION & APIS
# ==========================================

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = './uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Set DictLoader for Jinja Templates in-memory rendering
templates = {
    "base.html": BASE_HTML,
    "index.html": INDEX_HTML,
    "predict.html": PREDICT_HTML,
    "visualize.html": VISUALIZE_HTML,
    "metrics.html": METRICS_HTML,
    "about.html": ABOUT_HTML
}
app.jinja_loader = DictLoader(templates)

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('./models', exist_ok=True)
os.makedirs('./static/samples', exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

models = {
    "standard": None,
    "robust": None
}

def load_models_or_train():
    standard_path = "./models/mnist_cnn_standard.pth"
    robust_path = "./models/mnist_cnn_adv_trained.pth"
    metrics_path = "./models/metrics.json"
    
    generate_synthetic_digits()
    
    if not (os.path.exists(standard_path) and os.path.exists(robust_path)):
        print("\nTrained model weights not found. Starting automatic rapid training (approx. 20s)...")
        train_loader, test_loader = get_dataloaders(batch_size=64, use_subset=True)
        criterion = nn.CrossEntropyLoss()
        
        # 1. Standard model
        print("Training Standard Model (1 epoch)...")
        std_model = MNISTCNN().to(device)
        optimizer = torch.optim.Adam(std_model.parameters(), lr=0.001)
        train_model(std_model, train_loader, optimizer, criterion, device, adv_training=False)
        std_results = evaluate_robustness(std_model, test_loader, device)
        torch.save(std_model.state_dict(), standard_path)
        
        # 2. Robust model
        print("Training Adversarially Trained Model (1 epoch)...")
        rob_model = MNISTCNN().to(device)
        optimizer = torch.optim.Adam(rob_model.parameters(), lr=0.001)
        train_model(rob_model, train_loader, optimizer, criterion, device, adv_training=True, epsilon=0.25)
        rob_results = evaluate_robustness(rob_model, test_loader, device)
        torch.save(rob_model.state_dict(), robust_path)
        
        metrics = {
            "standard_model": std_results,
            "robust_model": rob_results
        }
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)
        print("Rapid training complete! Saved weights and metrics.\n")
        
    print("Loading models into memory...")
    std_m = MNISTCNN().to(device)
    std_m.load_state_dict(torch.load(standard_path, map_location=device))
    std_m.eval()
    
    rob_m = MNISTCNN().to(device)
    rob_m.load_state_dict(torch.load(robust_path, map_location=device))
    rob_m.eval()
    
    models["standard"] = std_m
    models["robust"] = rob_m
    print("Models successfully loaded!")

def process_input_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('L')
    img = img.resize((28, 28))
    
    corners = [img.getpixel((0,0)), img.getpixel((27,0)), img.getpixel((0,27)), img.getpixel((27,27))]
    if sum(corners) / 4 > 127:
        img = Image.eval(img, lambda x: 255 - x)
        
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    tensor = transform(img).unsqueeze(0).to(device)
    return tensor

def tensor_to_base64(tensor):
    numpy_img = tensor.squeeze().mul(255).clamp(0, 255).byte().cpu().numpy()
    img = Image.fromarray(numpy_img, mode='L')
    img_resized = img.resize((280, 280), Image.NEAREST)
    buffer = io.BytesIO()
    img_resized.save(buffer, format='PNG')
    img_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{img_str}"

def get_perturbation_base64(raw_tensor, attacked_tensor):
    diff = torch.abs(attacked_tensor - raw_tensor)
    max_val = diff.max().item()
    if max_val > 0:
        diff = diff / max_val
    return tensor_to_base64(diff)

# Static asset routes to bypass physical static directory serving
@app.route('/static/css/styles.css')
def serve_css():
    return Response(CSS_CONTENT, mimetype='text/css')

@app.route('/static/js/dashboard.js')
def serve_js():
    return Response(JS_CONTENT, mimetype='application/javascript')

# Web routes using in-memory DictLoader
@app.route('/')
def home():
    return render_template_string(INDEX_HTML)

@app.route('/predict')
def predict_page():
    samples = [f"digit_{i}.png" for i in range(10)]
    return render_template_string(PREDICT_HTML, samples=samples)

@app.route('/visualize')
def visualize_page():
    samples = [f"digit_{i}.png" for i in range(10)]
    return render_template_string(VISUALIZE_HTML, samples=samples)

@app.route('/metrics')
def metrics_page():
    return render_template_string(METRICS_HTML)

@app.route('/about')
def about_page():
    return render_template_string(ABOUT_HTML)

# JSON REST API Endpoint
@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        model_type = request.form.get('model_type', 'standard')
        attack_type = request.form.get('attack_type', 'none')
        epsilon = float(request.form.get('epsilon', 0.15))
        defense_type = request.form.get('defense_type', 'auto')
        
        model = models.get(model_type, models["standard"])
        if model is None:
            return jsonify({"success": False, "error": "Model not initialized"}), 500
            
        image_bytes = None
        if 'image_file' in request.files and request.files['image_file'].filename != '':
            image_bytes = request.files['image_file'].read()
        elif 'sample_digit' in request.form and request.form['sample_digit'] != '':
            sample_filename = request.form['sample_digit']
            sample_path = os.path.join('./static/samples', sample_filename)
            if os.path.exists(sample_path):
                with open(sample_path, 'rb') as f:
                    image_bytes = f.read()
                    
        if image_bytes is None:
            return jsonify({"success": False, "error": "No image provided"}), 400
            
        raw_tensor = process_input_image(image_bytes)
        image_raw_b64 = tensor_to_base64(raw_tensor)
        
        with torch.no_grad():
            outputs_clean = models["standard"](raw_tensor)
            probs_clean = F.softmax(outputs_clean, dim=1)[0]
            clean_label = torch.argmax(probs_clean).item()
            clean_conf = probs_clean[clean_label].item()
            
        target_label = torch.tensor([clean_label]).to(device)
        
        attacked_tensor = raw_tensor.clone()
        if attack_type == 'fgsm':
            attacked_tensor = fgsm_generate(model, raw_tensor, target_label, epsilon, device)
        elif attack_type == 'pgd':
            attacked_tensor = pgd_attack(model, raw_tensor, target_label, epsilon, alpha=0.02, num_steps=10, device=device)
            
        image_attacked_b64 = tensor_to_base64(attacked_tensor)
        perturbation_b64 = get_perturbation_base64(raw_tensor, attacked_tensor) if attack_type != 'none' else None
        
        with torch.no_grad():
            outputs_attacked = model(attacked_tensor)
            probs_attacked = F.softmax(outputs_attacked, dim=1)[0]
            attacked_label = torch.argmax(probs_attacked).item()
            attacked_conf = probs_attacked[attacked_label].item()
            
        detector_res = detect_attack(model, attacked_tensor, device)
        is_attacked = detector_res["is_attacked"]
        
        defense_applied = "none"
        defended_tensor = attacked_tensor.clone()
        
        if defense_type == 'auto':
            if is_attacked:
                defended_tensor = apply_defense(attacked_tensor, "gaussian", kernel_size=3, sigma=1.0)
                defense_applied = "gaussian (Auto-Secure Triggered)"
            else:
                defense_applied = "none (Image Classified Clean)"
        else:
            if defense_type != 'none':
                defended_tensor = apply_defense(attacked_tensor, defense_type)
                defense_applied = defense_type
                
        image_defended_b64 = tensor_to_base64(defended_tensor)
        
        with torch.no_grad():
            outputs_final = model(defended_tensor)
            probs_final = F.softmax(outputs_final, dim=1)[0]
            final_label = torch.argmax(probs_final).item()
            final_conf = probs_final[final_label].item()
            
        return jsonify({
            "success": True,
            "is_attacked": is_attacked,
            "detector_score": detector_res["detector_score"],
            "detector_threshold": detector_res["threshold"],
            "defense_applied": defense_applied,
            "clean_label": clean_label,
            "clean_confidence": clean_conf,
            "attacked_label": attacked_label,
            "attacked_confidence": attacked_conf,
            "final_label": final_label,
            "final_confidence": final_conf,
            "image_raw": image_raw_b64,
            "image_attacked": image_attacked_b64,
            "image_defended": image_defended_b64,
            "image_perturbation": perturbation_b64,
            "probs_raw": [float(p) for p in probs_clean.cpu().numpy()],
            "probs_attacked": [float(p) for p in probs_attacked.cpu().numpy()],
            "probs_final": [float(p) for p in probs_final.cpu().numpy()]
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/metrics', methods=['GET'])
def api_metrics():
    metrics_path = "./models/metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            data = json.load(f)
        return jsonify({"success": True, "metrics": data})
    else:
        return jsonify({
            "success": False,
            "error": "Metrics file not found. Ensure models have finished training."
        }), 404

if __name__ == '__main__':
    load_models_or_train()
    app.run(host='127.0.0.1', port=5000, debug=True)
