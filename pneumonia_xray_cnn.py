# pneumonia_xray_cnn.py
# Deep learning for medical image classification (pneumonia vs normal)

import os
import glob
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torchsummary import summary

from sklearn.metrics import roc_curve, auc
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image

# ----------------------------------------------------------------------
# Reproducibility and device
# ----------------------------------------------------------------------

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

seed = 89802024
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ----------------------------------------------------------------------
# Data paths and visualization helper
# ----------------------------------------------------------------------

# Change this to your dataset root
data_dir = "/panfs/jay/groups/7/csci5980/madhu047/MP3/chest_xray"


def plot_samples(data_dir, split="train"):
    fig, ax = plt.subplots(1, 2, figsize=(12, 12))
    set_path = os.path.join(data_dir, split)

    normal_files = sorted(glob.glob(os.path.join(set_path, "NORMAL/*.jpeg")))
    pneumonia_files = sorted(glob.glob(os.path.join(set_path, "PNEUMONIA/*.jpeg")))

    normal_image_path = normal_files[0]
    pneumonia_image_path = pneumonia_files[0]

    ax[0].imshow(plt.imread(normal_image_path), cmap="gray")
    ax[0].set_title("NORMAL")

    ax[1].imshow(plt.imread(pneumonia_image_path), cmap="gray")
    ax[1].set_title("PNEUMONIA")

    plt.show()


plot_samples(data_dir, "val")

# ----------------------------------------------------------------------
# Transforms, datasets, dataloaders
# ----------------------------------------------------------------------

target_size = (112, 112)

transform = transforms.Compose(
    [
        transforms.Resize(target_size),
        transforms.ToTensor(),
        # ImageNet normalization (useful when we later use MobileNet)
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

train_dataset_full = datasets.ImageFolder(
    root=os.path.join(data_dir, "train"), transform=transform
)
test_dataset = datasets.ImageFolder(
    root=os.path.join(data_dir, "test"), transform=transform
)

train_size = int(0.8 * len(train_dataset_full))
valid_size = len(train_dataset_full) - train_size
train_dataset, valid_dataset = random_split(
    train_dataset_full, [train_size, valid_size]
)

batch_size = 64
train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=False, num_workers=0
)
valid_loader = DataLoader(
    valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
)


def verify_loader_size(dataloader, dataset):
    samples = 0
    for batch, _ in dataloader:
        samples += len(batch)
    return samples == len(dataset)


assert verify_loader_size(train_loader, train_dataset)
assert verify_loader_size(valid_loader, valid_dataset)
assert verify_loader_size(test_loader, test_dataset)

# ----------------------------------------------------------------------
# Shallow CNN
# ----------------------------------------------------------------------


class CNNShallow(nn.Module):
    def __init__(self, input_shape=(112, 112, 3)):
        super(CNNShallow, self).__init__()
        in_channels = input_shape[2]

        self.conv1 = nn.Conv2d(
            in_channels=in_channels, out_channels=64, kernel_size=3, padding=1
        )
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=4, stride=2)

        self.conv2 = nn.Conv2d(
            in_channels=64, out_channels=64, kernel_size=3, padding=1
        )
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=4, stride=2)

        self.flatten = nn.Flatten()

        # Compute flattened size given input 112x112 and two pool layers (4x4, stride 2)
        # You can hard-code based on summary: 64 * 25 * 25 = 40000
        self.linear = nn.Linear(64 * 25 * 25, 2)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.linear(x)
        return x


cnn_model = CNNShallow()
print(cnn_model)
summary(cnn_model, (3, 112, 112), device="cpu")

# ----------------------------------------------------------------------
# Generic training utilities
# ----------------------------------------------------------------------

from tqdm import tqdm


def train_model(
    model,
    loss_module,
    optimizer,
    train_loader,
    valid_loader,
    device,
    path_prefix="model",
    epochs=20,
):
    training_losses = []
    validation_losses = []

    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        progress_bar = tqdm(
            train_loader,
            desc=f"Training epoch {epoch + 1}/{epochs}",
            leave=False,
            unit="mini-batch",
        )

        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_module(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        train_loss = running_loss / len(train_loader)

        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = loss_module(outputs, labels)
                running_loss += loss.item()

        valid_loss = running_loss / len(valid_loader)

        print(
            f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, "
            f"Valid Loss: {valid_loss:.4f}"
        )

        torch.save(model.state_dict(), f"{path_prefix}_epoch_{epoch+1}.pt")

        training_losses.append(train_loss)
        validation_losses.append(valid_loss)

    return training_losses, validation_losses


def plot_learning_curves(training_losses, validation_losses):
    assert len(training_losses) == len(validation_losses)
    plt.figure(figsize=(8, 5))
    plt.plot(training_losses, label="Training loss")
    plt.plot(validation_losses, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Learning curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def test_model(model, test_loader, device):
    model.eval()
    model.to(device)

    true_labels = []
    predicted_probabilities = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            probs = torch.softmax(outputs, dim=1)[:, 1]  # probability of pneumonia
            predicted_probabilities.extend(probs.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())

    return true_labels, predicted_probabilities


def plot_roc_curve(labels, probs, title="ROC curve"):
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# Train shallow CNN
# ----------------------------------------------------------------------

cnn_model = CNNShallow().to(device)
loss_module = nn.CrossEntropyLoss()
optimizer = optim.Adam(cnn_model.parameters(), lr=1e-4)

training_losses, validation_losses = train_model(
    cnn_model,
    loss_module,
    optimizer,
    train_loader,
    valid_loader,
    device,
    path_prefix="cnn-shallow",
    epochs=20,
)
plot_learning_curves(training_losses, validation_losses)

# Example: load an “optimal” epoch (adjust epoch number based on curves)
best_epoch = 7
cnn_model_best = CNNShallow()
cnn_model_best.load_state_dict(torch.load(f"cnn-shallow_epoch_{best_epoch}.pt"))
true_labels_shallow, probs_shallow = test_model(
    cnn_model_best, test_loader, device
)
plot_roc_curve(true_labels_shallow, probs_shallow, title="ROC – Shallow CNN")

# ----------------------------------------------------------------------
# Deep CNN
# ----------------------------------------------------------------------


class CNNDeep(nn.Module):
    def __init__(self):
        super(CNNDeep, self).__init__()

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()

        # 112x112 -> /2 -> 56x56 -> /2 -> 28x28 -> /2 -> 14x14
        self.fc1 = nn.Linear(64 * 14 * 14, 512)
        self.relu4 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.25)

        self.fc2 = nn.Linear(512, 2)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.dropout1(self.relu4(self.fc1(x)))
        x = self.fc2(x)
        return x


cnn_deep_model = CNNDeep()
print(cnn_deep_model)
summary(cnn_deep_model, (3, 112, 112), device="cpu")

cnn_deep_model = CNNDeep().to(device)
loss_module = nn.CrossEntropyLoss()
optimizer = optim.Adam(cnn_deep_model.parameters(), lr=1e-4)

training_losses_deep, validation_losses_deep = train_model(
    cnn_deep_model,
    loss_module,
    optimizer,
    train_loader,
    valid_loader,
    device,
    path_prefix="cnn-deep",
    epochs=20,
)
plot_learning_curves(training_losses_deep, validation_losses_deep)

best_epoch_deep = 14
cnn_deep_best = CNNDeep()
cnn_deep_best.load_state_dict(torch.load(f"cnn-deep_epoch_{best_epoch_deep}.pt"))
true_labels_deep, probs_deep = test_model(cnn_deep_best, test_loader, device)
plot_roc_curve(true_labels_deep, probs_deep, title="ROC – Deep CNN")

# ----------------------------------------------------------------------
# Pretrained MobileNetV2 (transfer learning)
# ----------------------------------------------------------------------

weights = MobileNet_V2_Weights.DEFAULT
mobilenet = mobilenet_v2(weights=weights)

num_classes = 2
in_features = mobilenet.classifier[1].in_features
mobilenet.classifier[1] = nn.Linear(in_features, num_classes)

print(mobilenet)
summary(mobilenet, (3, 112, 112), device="cpu")

mobilenet = mobilenet.to(device)
loss_module = nn.CrossEntropyLoss()
optimizer = optim.Adam(mobilenet.parameters(), lr=1e-4)

training_losses_m, validation_losses_m = train_model(
    mobilenet,
    loss_module,
    optimizer,
    train_loader,
    valid_loader,
    device,
    path_prefix="mobilenet",
    epochs=10,
)
plot_learning_curves(training_losses_m, validation_losses_m)

best_epoch_mobile = 6
mobilenet_best = mobilenet_v2(weights=weights)
mobilenet_best.classifier[1] = nn.Linear(in_features, num_classes)
mobilenet_best.load_state_dict(torch.load(f"mobilenet_epoch_{best_epoch_mobile}.pt"))
mobilenet_best = mobilenet_best.to(device)

true_labels_mobile, probs_mobile = test_model(
    mobilenet_best, test_loader, device
)
plot_roc_curve(
    true_labels_mobile, probs_mobile, title="ROC – MobileNetV2 fine-tuned"
)

# ----------------------------------------------------------------------
# Grad-CAM visualization for MobileNetV2
# ----------------------------------------------------------------------

train_dataset_path = os.path.join(data_dir, "train")
pneumonia_files = glob.glob(
    os.path.join(train_dataset_path, "PNEUMONIA", "*.jpeg")
)
random_images = random.sample(pneumonia_files, 6)

# Use the fine-tuned mobilenet_best
model = mobilenet_best
model.eval()

target_layers = [model.features[-1]]
cam = GradCAM(model=model, target_layers=target_layers)


def load_and_preprocess_image(image_path, transform):
    image = Image.open(image_path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    input_tensor = transform(image)
    input_tensor = input_tensor.unsqueeze(0)
    return input_tensor, image


def visualize_gradcam(model, cam, image_paths, transform):
    model.eval()
    fig, ax = plt.subplots(3, 2, figsize=(18, 18))

    for i, image_path in enumerate(image_paths):
        row = i // 2
        col = i % 2

        input_tensor, image = load_and_preprocess_image(image_path, transform)
        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probs_full = torch.softmax(outputs, dim=1)
            prob_positive = float(probs_full[0, 1].cpu().item())

        if prob_positive > 0.5:
            predicted_label = "PNEUMONIA"
            display_prob = prob_positive
        else:
            predicted_label = "NORMAL"
            display_prob = 1.0 - prob_positive

        grayscale_cam = cam(input_tensor=input_tensor, targets=None)
        grayscale_cam = grayscale_cam[0, :]
        image_np = np.array(image, dtype=np.float32) / 255.0

        resized_cam = np.array(
            Image.fromarray(grayscale_cam).resize(
                image_np.shape[:2][::-1]
            )
        )
        visualization = show_cam_on_image(
            image_np, resized_cam, use_rgb=True
        )

        ax[row, col].imshow(visualization)
        ax[row, col].set_title(
            f"Predicted: {predicted_label} (p = {display_prob:.4f})"
        )
        ax[row, col].axis("off")

    plt.tight_layout()
    plt.show()


visualize_gradcam(model, cam, random_images, transform)
