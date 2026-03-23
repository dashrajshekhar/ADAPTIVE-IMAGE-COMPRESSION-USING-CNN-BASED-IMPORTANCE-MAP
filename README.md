# ADAPTIVE-IMAGE-COMPRESSION-USING-CNN-BASED-IMPORTANCE-MAP
CNN-guided adaptive image compression using importance maps and DCT. The model prioritizes salient regions to preserve quality while achieving efficient compression, outperforming traditional JPEG in rate–distortion performance (RMSE, BPP).

## 🚀 Overview
This project implements an **adaptive image compression system** that combines **Convolutional Neural Networks (CNN)** with **DCT-based compression (JPEG-like)** techniques.

Unlike traditional JPEG, which applies uniform compression, this method uses **importance maps** to preserve visually significant regions while compressing less important areas more aggressively.

---

## 🧠 Key Idea
- A **CNN model** predicts an **importance map** for each image.
- Important regions are compressed with **higher quality**.
- Less important regions are compressed more to **save space**.

---

## ⚙️ Features
- CNN-based importance map prediction  
- Adaptive JPEG compression (DCT + Quantization)  
- Standard vs Adaptive compression comparison  
- Performance evaluation using:
  - RMSE (Root Mean Square Error)
  - BPP (Bits Per Pixel)  
- Visualization of compression results  

---

## 🏗️ Project Structure

```
├── train_model.ipynb        # Train CNN for importance map
├── test_model.ipynb         # Evaluate model & pipeline
├── compression_engine.ipynb # Core compression logic
├── compression_utils.py     # Helper functions
├── dataset/                 # Input images
├── importance_cnn.pth       # Trained model
```

---

## 🔍 How It Works

### 1. Importance Map Generation
- Uses gradient-based methods (e.g., Sobel filters)
- CNN learns to predict importance from input images

### 2. CNN Model
- Multi-layer convolutional network
- Outputs a single-channel importance map

### 3. Compression Pipeline
- Importance map guides compression strength
- High importance → low compression (better quality)
- Low importance → high compression (more saving)

### 4. JPEG-Based Processing
- Block-wise DCT
- Quantization
- Inverse DCT for reconstruction

---

## 📊 Evaluation Metrics
- RMSE → Reconstruction error  
- BPP → Compression efficiency  
- Rate-Distortion → Quality vs compression trade-off  

---

## 🧪 Experiments
- Single image testing  
- Batch processing  
- Adaptive vs Standard comparison  
- Visualization of outputs  

---

## 🛠️ Installation

```bash
pip install torch torchvision
pip install numpy opencv-python matplotlib tqdm
```

---

## ▶️ Usage

### Train Model
```bash
run train_model.ipynb
```

### Test Model
```bash
run test_model.ipynb
```

### Run Compression
```bash
run compression_engine.ipynb
```

---

## 📈 Results
- Preserves important image regions effectively  
- Better perceptual quality than standard JPEG  
- Efficient compression at lower bit rates  

---

## 💡 Future Improvements
- Use advanced architectures (UNet, Transformers)
- Real-time compression
- Extend to video compression  

---

## 👨‍💻 Author
Rajshekhar Dash
