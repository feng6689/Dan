import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import hadamard
from PIL import Image

def generate_haar_matrix(n):
    n = int(n)
    if n == 1:
        return np.array([[1.0]])
    
    h = generate_haar_matrix(n // 2)
    h_n = np.zeros((n, n))
    h_n[:n//2, :] = np.kron(h, [1, 1])
    h_n[n//2:, :] = np.kron(h, [1, -1])
    
    for i in range(n):
        norm = np.linalg.norm(h_n[i, :])
        if norm > 0:
            h_n[i, :] /= norm
    
    return h_n

class HaarGenerator:
    def __init__(self, size):
        self.size = size
        self.N_pixels = size * size
        self.H = generate_haar_matrix(self.N_pixels)

    def get_pattern_pair(self, index):
        row = self.H[index, :]
        pattern_pos = (row.reshape((self.size, self.size)) + 1) / 2
        pattern_neg = 1 - pattern_pos
        return pattern_pos, pattern_neg

    def get_all_patterns(self):
        patterns = []
        for i in range(self.N_pixels):
            p_pos, p_neg = self.get_pattern_pair(i)
            patterns.append((p_pos, p_neg))
        return patterns

class HGenerator:
    def __init__(self, size):
        self.size = size
        self.N_pixels = size * size
        self.H = hadamard(self.N_pixels)

    def get_pattern_pair(self, index):
        row = self.H[index, :]
        pattern_pos = (row.reshape((self.size, self.size)) + 1) / 2
        pattern_neg = 1 - pattern_pos
        return pattern_pos, pattern_neg

    def get_all_patterns(self):
        patterns = []
        for i in range(self.N_pixels):
            p_pos, p_neg = self.get_pattern_pair(i)
            patterns.append((p_pos, p_neg))
        return patterns

class Measurement:
    def __init__(self, scene_image, noise_type, noise_param):
        self.clean_scene = scene_image.astype(np.float32)
        self.H, self.W = self.clean_scene.shape
        self.N_pixels = self.H * self.W
        self.noise_type = noise_type
        self.noise_param = noise_param

    def add_noise(self, image):
        img = image.copy()
        if self.noise_type == 'gaussian':
            noise = np.random.normal(0, self.noise_param, img.shape)
            img = img + noise
        elif self.noise_type == 'salt_pepper':
            salt = np.random.rand(*img.shape) < self.noise_param/2
            pepper = np.random.rand(*img.shape) < self.noise_param/2
            img[salt] = 1.0
            img[pepper] = 0.0
        elif self.noise_type == 'none':
            pass
        else:
            raise ValueError(f"不支持的噪声类型:")

        img = np.clip(img, 0.0, 1.0)
        return img

    def measure_single_pattern_pair(self, pattern_pos, pattern_neg):
        noisy_scene = self.add_noise(self.clean_scene)
        I_pos = np.sum(noisy_scene * pattern_pos)
        I_neg = np.sum(noisy_scene * pattern_neg)
        return I_pos - I_neg

    def full_measurement(self, pattern_generator):
        measurements = []
        for i in range(self.N_pixels):
            p_pos, p_neg = pattern_generator.get_pattern_pair(i)
            m = self.measure_single_pattern_pair(p_pos, p_neg)
            measurements.append(m)
        return np.array(measurements)

class HaarReconstructor:
    def __init__(self, measurements, image_size):
        self.measurements = measurements.astype(np.float32)
        self.size = image_size
        self.N_pixels = self.size * self.size

    def reconstruct_direct(self):
        H = generate_haar_matrix(self.N_pixels)
        img_vec = H.T @ self.measurements
        img_vec = img_vec / self.N_pixels
        return img_vec.reshape((self.size, self.size))

class HReconstructor:
    def __init__(self, measurements, image_size):
        self.measurements = measurements.astype(np.float32)
        self.size = image_size
        self.N_pixels = self.size * self.size

    def reconstruct_direct(self):
        H = hadamard(self.N_pixels)
        img_vec = H.T @ self.measurements
        img_vec = img_vec / self.N_pixels
        return img_vec.reshape((self.size, self.size))

def SPI(image_path, target_size=128, noise_type='gaussian', noise_param=0.50, 
        show_plot=True, pattern_type='haar'):
    
    img = Image.open(image_path).convert('L')
    img = img.resize((target_size, target_size))
    scene = np.array(img, dtype=np.float32) / 255.0

    if pattern_type == 'haar':
        pattern_gen = HaarGenerator(target_size)
        Reconstructor = HaarReconstructor
        pattern_name = 'Haar Wavelet'
    elif pattern_type == 'hadamard':
        pattern_gen = HGenerator(target_size)
        Reconstructor = HReconstructor
        pattern_name = 'Hadamard'
    else:
        raise ValueError(f"不支持的图案类型: {pattern_type}")

    simulator = Measurement(scene, noise_type, noise_param)
    measurements = simulator.full_measurement(pattern_gen)

    reconstructor = Reconstructor(measurements, target_size)
    reconstructed_img = reconstructor.reconstruct_direct()
    reconstructed_img = np.clip(reconstructed_img, 0, 1)

    if show_plot:
        plt.figure(figsize=(15, 6))
        plt.subplot(1, 3, 1)
        plt.imshow(img, cmap='gray')
        plt.title('original')
        plt.axis('off')

        noisy_scene = simulator.add_noise(simulator.clean_scene)
        plt.subplot(1,3,2)
        plt.imshow(noisy_scene, cmap='gray')
        plt.title(f'Noisy({noise_type})')
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.imshow(reconstructed_img, cmap='gray')
        plt.title(f'after ({pattern_name} SPI)')
        plt.axis('off')

        plt.tight_layout()
        plt.show()

    return reconstructed_img

if __name__ == "__main__":
    img_path = "3.jpg"
    print("运行Haar小波单像素成像...")
    result = SPI(img_path, target_size=128, pattern_type='haar')
    
    print("\n运行哈达玛单像素成像（对比）...")
    result_hadamard = SPI(img_path, target_size=128, pattern_type='hadamard')
