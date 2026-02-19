# 🧠 Multimodal OCR Model — Insurance ID Classifier

A PyTorch neural network that classifies insurance document ID codes as **primary or secondary** using both the scanned image AND the insurance type as inputs.

---

## 📌 The Problem

DigiNsure Inc. has thousands of scanned insurance documents sitting in storage. Each document has an ID code that needs to be labeled — is it a **primary ID** or a **secondary ID**? Doing this by hand is slow and error-prone.

The challenge: a scanned image alone doesn't tell the full story. Knowing the **type of insurance** (home, life, auto, health, or other) gives critical context that changes how an ID should be classified. That's where multimodal learning comes in.

---

## 🏗️ Model Architecture — `OCRModel`

Two separate input branches feed into a shared classifier:

```
Image (1×64×64) ──→ image_layer  ──→ 128 features ──┐
                                                      ├──→ cat(138) ──→ combined_layer ──→ 64 classes
Type  (5,)      ──→ type_layer   ──→  10 features ──┘
```

### 🖼️ Image Branch (`image_layer`)
| Layer | Input Size | Output Size | Notes |
|-------|-----------|-------------|-------|
| Conv2d | 1×64×64 | 16×64×64 | kernel=3, padding=1 |
| ReLU + MaxPool | 16×64×64 | 16×32×32 | halves spatial dims |
| Conv2d | 16×32×32 | 64×32×32 | kernel=3, padding=1 |
| ReLU + MaxPool | 64×32×32 | 64×16×16 | halves again |
| Flatten | 64×16×16 | 16,384 | collapses to 1D |
| Linear | 16,384 | 128 | compressed feature vector |

### 📋 Type Branch (`type_layer`)
| Layer | Input | Output | Notes |
|-------|-------|--------|-------|
| Linear | 5 | 10 | one-hot encoded type → learned features |
| ReLU | 10 | 10 | activation |

### 🔗 Combined Classifier (`combined_layer`)
| Layer | Input | Output |
|-------|-------|--------|
| Linear | 138 (128+10) | 64 |
| ReLU | 64 | 64 |

---

## ⚙️ Training Setup

```python
model     = OCRModel(num_types=5, num_classes=64)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()
epochs    = 10
```

---

## 📉 Training Results

| Epoch | Loss | Note |
|-------|------|------|
| 1 | 3.1588 | Model is guessing |
| 2 | 0.8896 | **↓ 72% drop — model finds the signal** |
| 3 | 0.7266 | Continuing to refine |
| 5 | 0.8967 | Minor fluctuation (normal) |
| 7 | 0.7004 | Settling in |
| 10 | 0.7408 | Stable and converged |

The loss nosedived from **3.16 → 0.89** between epochs 1 and 2 — a 72% reduction in a single pass. After that the model fine-tuned steadily, with small oscillations that are completely normal in stochastic gradient descent.

---

## 💡 Key Lessons Learned

- **Multimodal learning is just parallel branches + concatenation.** Two `nn.Sequential` modules, one `torch.cat()`, done.
- **Channel sizes cascade.** Change `out_channels` in one `Conv2d` and the next layer's `in_channels` must match — always trace the shape through.
- **Padding is not optional.** Missing `padding=1` on a `Conv2d` silently shrinks spatial dimensions, which breaks your `Linear` input size with a cryptic shape mismatch error.
- **`nn.Flatten()` before `nn.Linear()`.** Conv layers output 3D tensors — you must flatten before any fully connected layer.
- **Adam handles the learning rate for you.** A solid default for classification tasks with no manual schedule needed.

---

## 🗂️ Project Structure

```
├── ocr_insurance_dataset.pkl   # Dataset
├── ocr_model.py                # Model definition + training loop
└── README.md
```

---

## 🚀 How to Run

```python
import pickle
import torch
from torch.utils.data import DataLoader

dataset     = pickle.load(open('ocr_insurance_dataset.pkl', 'rb'))
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

model     = OCRModel(num_types=5, num_classes=64)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(10):
    running_loss = 0.0
    for (images, types), labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images, types)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch: [{epoch+1}/10], Loss: {running_loss/len(train_loader):.4f}")
```
