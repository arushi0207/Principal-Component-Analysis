from scipy.linalg import eigh
import numpy as np
import matplotlib.pyplot as plt

def load_and_center_dataset(filename):

    x = np.load(filename)
    mean = np.mean(x,axis=0)
    x_center = x - mean
    return x_center

def get_covariance(dataset):
    
    n = dataset.shape[0]
    S = np.dot(np.transpose(dataset),dataset) / (n-1)
    return S

def get_eig(S, k):

    eigenvalues, eigenvectors = eigh(S, subset_by_index=[S.shape[0] - k, S.shape[0] - 1])
    eigenvalues = eigenvalues[::-1]
    eigenvectors = eigenvectors[:, ::-1]

    return np.diag(eigenvalues), eigenvectors

def get_eig_prop(S, prop):

    eigenvalues, eigenvectors = eigh(S)
    eigenvalues = eigenvalues[::-1]
    eigenvectors = eigenvectors[:, ::-1]

    variance = np.sum(eigenvalues)
    proportion = (eigenvalues / variance) > prop

    Lambda = np.diag(eigenvalues[proportion])
    U = eigenvectors[:, proportion]

    return Lambda, U

def project_and_reconstruct_image(image, U):

    score = np.dot(np.transpose(U),image)
    pca = np.dot(U, score)
    return pca

def display_image(im_orig_fullres, im_orig, im_reconstructed):

    im_orig_fullres = im_orig_fullres.reshape(218, 178, 3)
    im_orig = im_orig.reshape(60,50)
    im_reconstructed = im_reconstructed.reshape(60,50)
    fig, (ax1, ax2, ax3) = plt.subplots(figsize=(9,3), ncols=3)
    fig.tight_layout()

    ax1.set_title("Original High Res")
    ax2.set_title("Original")
    ax3.set_title("Reconstructed")

    orig_highres = ax1.imshow(im_orig_fullres, aspect="equal")
    orig = ax2.imshow(im_orig, aspect="equal", cmap = "gray")
    reconstr = ax3.imshow(im_reconstructed, aspect="equal", cmap = "gray")

    fig.colorbar(orig, ax=ax2)
    fig.colorbar(reconstr, ax=ax3)

    plt.show()

    return fig, ax1, ax2, ax3

def perturb_image(image, U, sigma):
    
    score = np.dot(np.transpose(U), image)
    perturb = np.random.normal(0, sigma, score.shape)
    perturb_score = score + perturb

    perturb_image = np.dot(U, perturb_score)

    return perturb_image