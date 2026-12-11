# Scalable Hybrid Deep Learning Models for Individual Pharmacy Cost Prediction

This project presents a web-based prediction dashboard interface that implements, compares, and evaluates six advanced deep learning models (including novel hybrid architectures) designed to predict Medicaid quarterly pharmacy reimbursement costs (`totalamountreimbursed`) using the **CMS State Drug Utilization Data (SDUD)** for 2017.

## About the Project
Predicting individual pharmacy prescription costs is crucial for healthcare management, insurance underwriting, and resource planning. This project provides a scalable web interface powered by a **Flask** backend and a **Tailwind CSS / Chart.js** frontend to load pre-trained deep learning models and instantly predict reimbursement costs from 14 patient/drug features.

### Feature Representation (14 Inputs)
The model consumes the following attributes:
1. `utilizationtype` (FFS / MCO Utilization)
2. `state` (State or territory abbreviation)
3. `labelercode` (FDA Labeler identifier)
4. `productcode` (FDA Product identifier)
5. `packagesize` (FDA Package size code)
6. `year` (Reporting Year)
7. `quarter` (Reporting Quarter)
8. `suppressionused` (Whether suppression was applied to records)
9. `productname` (Brand or generic name of drug)
10. `unitsreimbursed` (Total volume of drug units)
11. `numberofprescriptions` (Prescription volume count)
12. `medicaidamountreimbursed` (Direct Medicaid payment amount)
13. `nonmedicaidamountreimbursed` (Non-Medicaid contribution)
14. `ndc` (National Drug Code number)

---

## Benchmarked Algorithms

We implement and compare six distinct deep learning architectures:

### 1. Autoencoder (AE)
- **Concept:** Traditional feed-forward compression and projection model.
- **Mechanism:** Compresses features down to a 16-dimensional bottleneck representation before decoding them to forecast the continuous reimbursement target.
- **Parameters:** 6,289

### 2. Gated Recurrent Unit (GRU)
- **Concept:** Sequential modeling adapted for tabular inputs.
- **Mechanism:** Transforms the 14 static features into a sequential sequence shape (14, 1) and models step-wise feature progression using 2-layer recurrent GRU cells (64 → 32).
- **Parameters:** 22,817

### 3. Auto-GRU (Hybrid Architecture)
- **Concept:** Structural and temporal representation fusion.
- **Mechanism:** Concurrently processes features through both a bottleneck Autoencoder (16 outputs) and a sequential GRU network (32 outputs). Both outputs are concatenated and regression-mapped to output cost.
- **Parameters:** 27,441

### 4. GoogLeNet (Inception Tabular)
- **Concept:** Multi-scale feature extraction.
- **Mechanism:** Implements parallel multi-size dense projection networks (representing $1\times 1$, $3\times 3$, and $5\times 5$ convolutions) to learn complex non-linear feature interactions at multiple dimensional granularities.
- **Parameters:** 11,009

### 5. ResNet (Residual Tabular)
- **Concept:** Deep skip connection learning.
- **Mechanism:** Employs 3 sequential Residual blocks with identity short-cut paths, preventing gradient vanishing and allowing high-fidelity numerical mapping.
- **Parameters:** 22,849

### 6. GR-Net (Hybrid Architecture)
- **Concept:** Multi-scale skip learning fusion.
- **Mechanism:** Merges GoogLeNet Inception features with ResNet skip-block representations into a single dense fusion head.
- **Parameters:** 18,433

---

### Quickstart Summary:
1. Navigate to the application root directory.
2. Initialize and activate a virtual environment (`venv`).
3. Install packages: `pip install -r requirements.txt`.
4. Verify paths in `config.py` point to your downloaded Keras models.
5. Run tests: `python verify_backend.py`.
6. Start the server: `python app.py` and open `http://127.0.0.1:5000/`.
