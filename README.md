# 🧬 Principal Component Analysis (PCA) – Facial Feature Reconstruction

This project implements **Principal Component Analysis (PCA)** for facial image compression, reconstruction, and visualization using the **CelebA dataset**.  
It demonstrates eigen-decomposition, dimensionality reduction, and how principal components can be used to reconstruct or perturb human face images.

---

## 🎯 Goals

- Explore **PCA** and its applications in facial image analysis  
- Learn to use **NumPy**, **SciPy**, and **Matplotlib** for linear algebra and visualization  
- Build a hands-on understanding of **dimensionality reduction** and **variance explanation**

---

## 📘 Summary

The program performs PCA on a 100-image subset of the **CelebA dataset**, where each image (60×50 grayscale) is treated as a 3,000-dimensional vector.  
It then identifies the directions (principal components) that explain the most variance and reconstructs facial images using these reduced components.

---

## 🧩 How It Works

### 1️⃣ Load and Center the Dataset
The dataset is centered by subtracting the mean face from each image:
$$
x_i^{(centered)} = x_i - \mu_x, \quad \text{where } \mu_x = \frac{1}{n}\sum_{i=1}^{n} x_i
$$

### 2️⃣ Compute Covariance Matrix
The sample covariance matrix is:
$$
S = \frac{1}{n-1}\sum_{i=1}^{n} x_i x_i^\top
$$

### 3️⃣ Eigen-Decomposition
Perform eigendecomposition of \(S\) using:
$$
S u_i = \lambda_i u_i
$$

Select the top-\(m\) eigenvalues and eigenvectors to form:
$$
\Lambda = \text{diag}(\lambda_1, \lambda_2, ..., \lambda_m), \quad U = [u_1, u_2, ..., u_m]
$$

### 4️⃣ PCA Projection
Each image \(x_i\) is projected to a lower-dimensional subspace:
$$
\alpha_i = U^\top x_i
$$

### 5️⃣ PCA Reconstruction
Reconstruct the image using the top components:
$$
x_i^{(PCA)} = U U^\top x_i = \sum_{j=1}^{m} \alpha_{ij} u_j
$$

If all eigenvectors are used (\(m = d\)), the reconstruction is exact.

### 6️⃣ Visualization
Display three images side by side using Matplotlib:
1. **Original High-Resolution Image**
2. **Compressed Grayscale Image (60×50)**
3. **Reconstructed Image**

### 7️⃣ Perturbation
Add Gaussian noise to the projection weights to explore latent-space perturbations:
$$
\tilde{\alpha}_i = \alpha_i + \mathcal{N}(0, \sigma^2)
$$
Reconstruct the perturbed image as:
$$
x_i^{(perturbed)} = U \tilde{\alpha}_i
$$

---

## 🧠 Implemented Functions

| Function | Description |
|-----------|--------------|
| `load_and_center_dataset(filename)` | Loads and centers the dataset around the mean |
| `get_covariance(dataset)` | Computes the covariance matrix |
| `get_eig(S, k)` | Returns top-k eigenvalues/eigenvectors |
| `get_eig_prop(S, prop)` | Returns eigenvectors explaining more than a given variance proportion |
| `project_and_reconstruct_image(image, U)` | Projects and reconstructs an image via PCA |
| `display_image(im_orig_fullres, im_orig, im_reconstructed)` | Displays side-by-side image visualizations |
| `perturb_image(image, U, sigma)` | Adds Gaussian noise to projection weights for perturbation analysis |

---

## 💻 Usage Example

```bash
python3 pca.py
```
## 📊 Concepts Demonstrated


- Dimensionality reduction using PCA
- Eigenvalues and eigenvectors of covariance matrices
- Image compression and reconstruction
- Variance explanation \& eigenvalue selection
- Gaussian noise perturbation and visualization

## 🧮 Skills Highlighted


Python · NumPy · SciPy · Matplotlib · Linear Algebra · Machine Learning Fundamentals

