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
print("🧠 PHISHING DETECTOR - BALANCED TRAINING")
print("="*60 + "\n")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"💻 Using device: {device}")
if device.type == 'cpu':
    print("   (Training on CPU - will take 20-30 minutes)")
print()

# ============================================
# STEP 1: LOAD AND BALANCE DATA
# ============================================

print("[1/5] 📂 Loading screenshots...")

phishing_images = list(Path('data/screenshots/phishing').glob('*.png'))
legitimate_images = list(Path('data/screenshots/legitimate').glob('*.png'))

print(f"   Original dataset:")
print(f"   • Phishing: {len(phishing_images)} screenshots")
print(f"   • Legitimate: {len(legitimate_images)} screenshots")

# FORCE BALANCE - Use equal numbers from each class
min_count = min(len(phishing_images), len(legitimate_images))
print(f"\n   ⚖️  Balancing to {min_count} images per class")

# Take equal numbers
phishing_images = phishing_images[:min_count]
legitimate_images = legitimate_images[:min_count]

# Prepare data
image_paths = []
labels = []

for img in phishing_images:
    image_paths.append(str(img))
    labels.append(1)  # 1 = phishing

for img in legitimate_images:
    image_paths.append(str(img))
    labels.append(0)  # 0 = legitimate

print(f"   ✓ Balanced dataset: {len(image_paths)} total images")
print(f"   ✓ Each class: {min_count} images (50/50 split)\n")

# Split into train/test
train_paths, test_paths, train_labels, test_labels = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"   Training set: {len(train_paths)} images")
print(f"   Testing set: {len(test_paths)} images\n")

# ============================================
# STEP 2: CREATE DATASET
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
            print(f"Error loading {self.paths[idx]}: {e}")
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
batch_size = 8
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

print(f"   ✓ Data loaders created (batch size: {batch_size})\n")

# ============================================
# STEP 3: BUILD MODEL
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

# BALANCED LOSS - Equal weight to both classes
class_weights = torch.tensor([1.0, 1.0]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Lower learning rate for stability
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

print(f"   ✓ Model created with balanced loss function")
print(f"   ✓ Total parameters: {sum(p.numel() for p in model.parameters()):,}\n")

# ============================================
# STEP 4: TRAIN MODEL
# ============================================

print("[4/5] 🎯 Training model...")
print("   (Training for 10 epochs - this takes 20-30 minutes)")
print("   Watch the prediction distribution - both classes should be predicted!\n")

os.makedirs('models/saved_models', exist_ok=True)

num_epochs = 10
best_accuracy = 0
start_time = time.time()

for epoch in range(num_epochs):
    print(f"{'='*60}")
    print(f"Epoch {epoch+1}/{num_epochs}")
    print(f"{'='*60}")
    
    # ============================================
    # TRAINING PHASE
    # ============================================
    model.train()
    train_correct = 0
    train_total = 0
    train_loss_sum = 0
    train_pred_phishing = 0
    train_pred_legitimate = 0
    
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
        
        # Count predictions per class
        train_pred_phishing += (predicted == 1).sum().item()
        train_pred_legitimate += (predicted == 0).sum().item()
    
    train_acc = 100 * train_correct / train_total if train_total > 0 else 0
    train_loss = train_loss_sum / len(train_loader)
    
    print(f"\n📊 TRAINING:")
    print(f"   Loss: {train_loss:.4f}")
    print(f"   Accuracy: {train_acc:.2f}%")
    print(f"   Predictions: {train_pred_phishing} phishing, {train_pred_legitimate} legitimate")
    
    # ============================================
    # TESTING PHASE
    # ============================================
    model.eval()
    test_correct = 0
    test_total = 0
    test_pred_phishing = 0
    test_pred_legitimate = 0
    
    # Per-class accuracy tracking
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
            
            test_total += labels_batch.size(0)
            test_correct += (predicted == labels_batch).sum().item()
            test_pred_phishing += (predicted == 1).sum().item()
            test_pred_legitimate += (predicted == 0).sum().item()
            
            # Per-class accuracy
            for i in range(len(labels_batch)):
                if labels_batch[i] == 1:  # Actual phishing
                    phishing_total += 1
                    if predicted[i] == labels_batch[i]:
                        phishing_correct += 1
                else:  # Actual legitimate
                    legitimate_total += 1
                    if predicted[i] == labels_batch[i]:
                        legitimate_correct += 1
    
    test_acc = 100 * test_correct / test_total if test_total > 0 else 0
    phishing_acc = 100 * phishing_correct / phishing_total if phishing_total > 0 else 0
    legitimate_acc = 100 * legitimate_correct / legitimate_total if legitimate_total > 0 else 0
    
    print(f"\n📊 TESTING:")
    print(f"   Overall Accuracy: {test_acc:.2f}%")
    print(f"   Phishing Detection: {phishing_acc:.2f}% ({phishing_correct}/{phishing_total})")
    print(f"   Legitimate Detection: {legitimate_acc:.2f}% ({legitimate_correct}/{legitimate_total})")
    print(f"   Predictions: {test_pred_phishing} phishing, {test_pred_legitimate} legitimate")
    
    # Save best model
    if test_acc > best_accuracy:
        best_accuracy = test_acc
        torch.save(model.state_dict(), 'models/saved_models/phishing_detector.pth')
        print(f"\n   ✅ NEW BEST MODEL SAVED! (Accuracy: {best_accuracy:.2f}%)")
    
    print()

training_time = time.time() - start_time

# ============================================
# STEP 5: FINAL EVALUATION
# ============================================

print(f"\n{'='*60}")
print("[5/5] 📊 Final Evaluation...")
print(f"{'='*60}\n")

model.eval()
final_correct = 0
final_total = 0
final_phishing_correct = 0
final_phishing_total = 0
final_legitimate_correct = 0
final_legitimate_total = 0

with torch.no_grad():
    for images, labels_batch in test_loader:
        images = images.to(device)
        labels_batch = labels_batch.to(device)
        
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        
        final_total += labels_batch.size(0)
        final_correct += (predicted == labels_batch).sum().item()
        
        for i in range(len(labels_batch)):
            if labels_batch[i] == 1:
                final_phishing_total += 1
                if predicted[i] == 1:
                    final_phishing_correct += 1
            else:
                final_legitimate_total += 1
                if predicted[i] == 0:
                    final_legitimate_correct += 1

final_accuracy = 100 * final_correct / final_total
final_phishing_acc = 100 * final_phishing_correct / final_phishing_total if final_phishing_total > 0 else 0
final_legitimate_acc = 100 * final_legitimate_correct / final_legitimate_total if final_legitimate_total > 0 else 0

# ============================================
# RESULTS SUMMARY
# ============================================

print(f"\n{'='*60}")
print("🎉 TRAINING COMPLETE!")
print(f"{'='*60}\n")

print(f"⏱️  Training Time: {training_time/60:.1f} minutes\n")

print(f"📊 FINAL RESULTS:")
print(f"   • Overall Accuracy: {final_accuracy:.2f}%")
print(f"   • Best Accuracy: {best_accuracy:.2f}%")
print(f"   • Phishing Detection: {final_phishing_acc:.2f}%")
print(f"   • Legitimate Detection: {final_legitimate_acc:.2f}%\n")

print(f"💾 Model saved at: models/saved_models/phishing_detector.pth\n")

# Performance assessment
print(f"{'='*60}")
print("📈 PERFORMANCE ASSESSMENT:")
print(f"{'='*60}")

if best_accuracy >= 85:
    print("   ✅ EXCELLENT! Model is production-ready!")
    print("   Both classes are detected accurately.")
elif best_accuracy >= 75:
    print("   ✅ GOOD! Model works well.")
    print("   Should handle most cases correctly.")
elif best_accuracy >= 65:
    print("   ⚠️  FAIR. Model is functional.")
    print("   Consider collecting more data for improvement.")
else:
    print("   ⚠️  NEEDS IMPROVEMENT.")
    print("   Collect more diverse screenshots and retrain.")

# Check balance
balance_diff = abs(final_phishing_acc - final_legitimate_acc)
print(f"\n🎯 CLASS BALANCE:")
if balance_diff < 10:
    print(f"   ✅ Well balanced! (Difference: {balance_diff:.1f}%)")
    print("   Model treats both classes fairly.")
elif balance_diff < 20:
    print(f"   ⚠️  Slightly imbalanced (Difference: {balance_diff:.1f}%)")
    print("   Consider balancing training data more.")
else:
    print(f"   ⚠️  Imbalanced (Difference: {balance_diff:.1f}%)")
    print("   One class is much easier to detect than the other.")

print(f"\n{'='*60}")
print("🚀 NEXT STEPS:")
print(f"{'='*60}")
print("   1. Restart your web app: python app.py")
print("   2. Test with Amazon screenshot (should show Legitimate)")
print("   3. Test with phishing screenshot (should show Phishing)")
print("   4. If still issues, try collecting 20+ more of each class")
print(f"{'='*60}\n")

input("Press Enter to exit...")