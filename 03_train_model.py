import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
from sklearn.model_selection import train_test_split
import os
import time

print("\n" + "="*60)
print("🧠 PHISHING DETECTOR - AI TRAINING")
print("="*60 + "\n")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"💻 Using device: {device}")
if device.type == 'cpu':
    print("   (Training on CPU - will take 10-20 minutes)")
else:
    print("   (Training on GPU - will be fast!)")
print()

# ============================================
# STEP 1: LOAD SCREENSHOTS
# ============================================

print("[1/5] 📂 Loading screenshots...")

phishing_images = list(Path('data/screenshots/phishing').glob('*.png'))
legitimate_images = list(Path('data/screenshots/legitimate').glob('*.png'))

print(f"   Found:")
print(f"   • Phishing: {len(phishing_images)} screenshots")
print(f"   • Legitimate: {len(legitimate_images)} screenshots")

if len(phishing_images) < 5 or len(legitimate_images) < 5:
    print("\n❌ ERROR: Not enough images!")
    print("   Need at least 5 of each type.")
    print("   Run: python 02_capture_screenshots_resume.py")
    input("\nPress Enter to exit...")
    exit(1)

# Prepare data
image_paths = []
labels = []

for img in phishing_images:
    image_paths.append(str(img))
    labels.append(1)  # 1 = phishing

for img in legitimate_images:
    image_paths.append(str(img))
    labels.append(0)  # 0 = legitimate

print(f"   • Total: {len(image_paths)} images")

# Split into train/test (80/20)
train_paths, test_paths, train_labels, test_labels = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"   • Training set: {len(train_paths)} images")
print(f"   • Testing set: {len(test_paths)} images")
print()

# ============================================
# STEP 2: CREATE DATASET CLASS
# ============================================

class PhishingDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.paths)
    
    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert('RGB')
            img = self.transform(img)
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return img, label
        except Exception as e:
            print(f"Error loading image {self.paths[idx]}: {e}")
            # Return a dummy tensor
            return torch.zeros(3, 224, 224), torch.tensor(0, dtype=torch.long)

print("[2/5] 🖼️  Preparing image transformations...")

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create datasets
train_dataset = PhishingDataset(train_paths, train_labels, transform)
test_dataset = PhishingDataset(test_paths, test_labels, transform)

# Create data loaders
batch_size = min(8, len(train_dataset))  # Adjust batch size based on data
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

print(f"   ✓ Data loaders created (batch size: {batch_size})")
print()

# ============================================
# STEP 3: BUILD AI MODEL
# ============================================

print("[3/5] 🧠 Building AI model...")

class PhishingDetector(nn.Module):
    def __init__(self):
        super(PhishingDetector, self).__init__()
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.model.fc.in_features, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )
    
    def forward(self, x):
        return self.model(x)

model = PhishingDetector().to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

total_params = sum(p.numel() for p in model.parameters())
print(f"   ✓ Model created")
print(f"   ✓ Total parameters: {total_params:,}")
print()

# ============================================
# STEP 4: TRAIN THE MODEL
# ============================================

print("[4/5] 🎯 Training model...")
print("   (This will take 10-20 minutes)")
print()

# Create models directory
os.makedirs('models/saved_models', exist_ok=True)

num_epochs = 5
best_accuracy = 0
start_time = time.time()

for epoch in range(num_epochs):
    print(f"Epoch {epoch+1}/{num_epochs}")
    print("-" * 50)
    
    # TRAINING PHASE
    model.train()
    train_correct = 0
    train_total = 0
    train_loss_sum = 0
    batch_count = 0
    
    for images, labels_batch in train_loader:
        images = images.to(device)
        labels_batch = labels_batch.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels_batch)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistics
        train_loss_sum += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_total += labels_batch.size(0)
        train_correct += (predicted == labels_batch).sum().item()
        batch_count += 1
    
    train_acc = 100 * train_correct / train_total if train_total > 0 else 0
    train_loss = train_loss_sum / batch_count if batch_count > 0 else 0
    
    print(f"   Training - Loss: {train_loss:.4f} | Accuracy: {train_acc:.2f}%")
    
    # TESTING PHASE
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for images, labels_batch in test_loader:
            images = images.to(device)
            labels_batch = labels_batch.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            test_total += labels_batch.size(0)
            test_correct += (predicted == labels_batch).sum().item()
    
    test_acc = 100 * test_correct / test_total if test_total > 0 else 0
    print(f"   Testing  - Accuracy: {test_acc:.2f}%")
    
    # Save best model
    if test_acc > best_accuracy:
        best_accuracy = test_acc
        torch.save(model.state_dict(), 'models/saved_models/phishing_detector.pth')
        print(f"   ✓ New best model saved! (Accuracy: {best_accuracy:.2f}%)")
    
    print()

training_time = time.time() - start_time

# ============================================
# STEP 5: FINAL EVALUATION
# ============================================

print("[5/5] 📊 Final evaluation...")

model.eval()
correct = 0
total = 0
phishing_correct = 0
phishing_total = 0
legitimate_correct = 0
legitimate_total = 0

with torch.no_grad():
    for images, labels_batch in test_loader:
        images = images.to(device)
        labels_batch = labels_batch.to(device)
        
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        
        total += labels_batch.size(0)
        correct += (predicted == labels_batch).sum().item()
        
        # Per-class accuracy
        for i in range(len(labels_batch)):
            if labels_batch[i] == 1:  # Phishing
                phishing_total += 1
                if predicted[i] == labels_batch[i]:
                    phishing_correct += 1
            else:  # Legitimate
                legitimate_total += 1
                if predicted[i] == labels_batch[i]:
                    legitimate_correct += 1

final_accuracy = 100 * correct / total if total > 0 else 0
phishing_acc = 100 * phishing_correct / phishing_total if phishing_total > 0 else 0
legitimate_acc = 100 * legitimate_correct / legitimate_total if legitimate_total > 0 else 0

# ============================================
# SHOW RESULTS
# ============================================

print("\n" + "="*60)
print("🎉 TRAINING COMPLETE!")
print("="*60)
print(f"Training time: {training_time/60:.1f} minutes")
print()
print(f"📊 RESULTS:")
print(f"   • Overall Accuracy: {final_accuracy:.2f}%")
print(f"   • Best Accuracy: {best_accuracy:.2f}%")
print(f"   • Phishing Detection: {phishing_acc:.2f}%")
print(f"   • Legitimate Detection: {legitimate_acc:.2f}%")
print()
print(f"💾 Model saved at: models/saved_models/phishing_detector.pth")
print("="*60)

# Performance assessment
print("\n📈 PERFORMANCE ASSESSMENT:")
if best_accuracy >= 85:
    print("   ✅ EXCELLENT! Your model is ready for production!")
elif best_accuracy >= 75:
    print("   ✅ GOOD! Model works well. Can improve with more data.")
elif best_accuracy >= 65:
    print("   ⚠️  FAIR. Consider collecting more screenshots for better accuracy.")
else:
    print("   ⚠️  Model needs more training data. Collect more screenshots.")

print("\n🚀 NEXT STEPS:")
print("   1. Test your model: python 04_test_website.py")
print("   2. Build web interface: Create app.py and templates/")
print("   3. Deploy online: Share with the world!")
print()

input("Press Enter to exit...")