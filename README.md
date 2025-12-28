# 1.Experimental Environment
## 1.1 Platform and Dependencies
-   **CPU**:ntel Core i9-13900K CPU (13th Gen), 32GB of memory
-   **GPU**: NVIDIA GeForce RTX 4090 with 24GB of VRAM
-   **Python**: 3.9
-   **Ultralytics**: 8.3.0
-   **torch**: 1.12.1
-   **torchvision**: 0.13.1
-   **torchaudio**: 0.12.1
-   **cudatoolkit**: 11.3

**Install additional dependencies**: `pip install -r requirements.txt`
## 1.2 Training Hyperparameters
-   **Epochs**: 100
-   **Imgsz**: 224
-   **Batch size**: 64
-   **Workers**: 4
-   **Optimizer**: SGD
-   **Momentum**: 0.937
-   **Weight_decay**: 0.0005
-   **Close_mosaic**: 10
-   **IoU Threshold**: : 0.7
## 1.3 Project Structure & Scripts
-   **Model Config**:  `ultralytics/cfg/models/Add11`.
-   **train.py**: Script for model training.
-   **val.py**: Script for validating the trained model.
-   **test.py**: Code for prediction visualization.
-   **TIDE.py**: Script to output TIDE evaluation metrics.
-   **Module Storage**: Improved model components are located in `ultralytics/nn/AddModules`.
-   **heatmap.py**: Script for generating Grad-CAM.
-   **Data Augmentation.py**: Script for data augmentation operations.
-   **plotting.py**: Script for calculating COCO metrics.
-   **plot_result.py**: Script for plotting comparison curves.
-	** requirements.txt**: List of required dependency libraries.

# 2.🚀 Core Architectural Enhancements

**APG-YOLO** adopts a co-design strategy specifically engineered to address inaccurate localization and background interference in steel surface defect detection. The core improvements are integrated into the following three modules:
## 2.1 Attention-based Intra-scale Feature Interaction (AIFI)
-   **Location**: `ultralytics/nn/modules/block.py` 
-   **Objective**: Enhance semantic discriminability and suppress background noise.
-   **Mechanism**: By integrating an *Axial-attention** mechanism within deep feature maps, the AIFI module captures long-range intra-scale dependencies. This allows the model to distinguish defect features from complex background textures, significantly reducing false positives in ambiguous scenarios.
## 2.2 Poly-Kernel Inception Block (PKI Block)
-   **Location**: `ultralytics/nn/AddModules/InceptionBottleneck.py`
-   **Objective**: Optimize feature representation for extreme scale variations.
-   **Mechanism**: Unlike standard convolutions, the PKI module decomposes large-kernel depthwise convolutions into multiple **parallel branches with varying receptive fields**. This structural diversity enables the model to simultaneously capture tiny point-like defects and elongated structural defects without a significant increase in computational overhead.
## 2.3 Generalized Feature Pyramid Network (GFPN)
-   **Location**: `ultralytics/nn/AddModules/CSPStage.py`
-   **Objective**: Bridge the semantic gap and achieve efficient feature aggregation.
-   **Mechanism**: The Neck architecture introduces the GFPN, utilizing **dense cross-level skip connections** and inter-scale interactions. This architecture facilitates the deep fusion of high-level semantic information with low-level spatial details, ensuring that fine-grained details are preserved throughout the deep feature extraction process.

# 3.Training & Usage Notes
-   **Dataset**: We use the **NEU-DET** dataset for steel surface defect detection. 
-   **Compatibility**: Ensure all dependency versions match the experimental environment for the code to run successfully. If you have any questions, please feel free to contact me.
-   **Code Customization**: To modify or add modules:   
    1.  Add your code `XXX.py` to `ultralytics/nn/AddModules/`.
    2.  Export it in `ultralytics/nn/AddModules/__init__.py` using `from .XXX import *`.  
    3.  Configure the corresponding mapping in `tasks.py`.

# 4. Citation Format
**Paper Title**: Enhanced multi-scale feature fusion for accurate steel surface defect detection  
**Journal**: The Visual Computer
