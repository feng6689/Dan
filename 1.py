import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import hadamard
from PIL import Image

#生成H图案
class HGenerator:
    def __init__(self, size):
        self.size = size
        self.N_pixels = size * size #总像素数
        self.H = hadamard(self.N_pixels) #调用hadamard函数生成大小为括号内的矩阵

    def get_pattern_pair(self, index): #获取第 index 个差分图案对（正图案和负图案）
        row = self.H[index, :] #取hadamard矩阵的一行
        pattern_pos = (row.reshape((self.size, self.size)) + 1) / 2 #差分
        pattern_neg = 1 - pattern_pos #副图案
        return pattern_pos, pattern_neg

    def get_all_patterns(self):
        patterns = [] #创建空列表
        for i in range(self.N_pixels):
            p_pos, p_neg = self.get_pattern_pair(i)
            patterns.append((p_pos, p_neg)) #将这两个图案添加到patterns的末尾
        print(patterns)
        return patterns

#差分测量
class Measurement:
    def __init__(self, scene_image, noise_type, noise_param):
        self.clean_scene = self.add_noise(scene_image, noise_type,noise_param)
        self.scene = self.clean_scene.astype(np.float32) #对输入的灰度图进行数据类型转化并保存
        self.H, self.W = self.clean_scene.shape #获取图像形状并进行赋值，高、宽
        self.N_pixels = self.H * self.W

    def add_noise(self, image, noise_type, param):
        img = image.copy()
        if noise_type == 'gaussian':
            noise = np.random.normal(0, param, img.shape)
            img = img + noise
        elif noise_type == 'salt_pepper':
            salt = np.random.rand(*img.shape) < param/2
            pepper = np.random.rand(*img.shape) < param/2
            img[salt] = 1.0
            img[pepper] = 0.0
        elif noise_type == 'none':
            pass
        else:
            raise ValueError(f"不支持的噪声类型:")

        img = np.clip(img, 0.0, 1.0)
        return img

    def measure_single_pattern_pair(self, pattern_pos, pattern_neg):
        I_pos = np.sum(self.scene * pattern_pos) #正图案照射时，单像素探测器收集到的总光强
        I_neg = np.sum(self.scene * pattern_neg)
        return I_pos - I_neg #返回差分测量值

    def full_measurement(self, pattern_generator):
        measurements = []
        for i in range(self.N_pixels):
            p_pos, p_neg = pattern_generator.get_pattern_pair(i)
            m = self.measure_single_pattern_pair(p_pos, p_neg)
            measurements.append(m)
        return np.array(measurements) #返回的是测量向量

#图像重建
class HReconstructor:
    def __init__(self, measurements, image_size):
        self.measurements = measurements.astype(np.float32)
        self.size = image_size
        self.N_pixels = self.size * self.size

    def reconstruct_direct(self):
        H = hadamard(self.N_pixels) #生成hadamard矩阵
        img_vec = H.T @ self.measurements #取H矩阵转置
        img_vec = img_vec / self.N_pixels #归一化向量中的每一个元素
        return img_vec.reshape((self.size, self.size))


def SPI(image_path, target_size=128, noise_type='gaussian', noise_param=0.50, show_plot=True):

    img = Image.open(image_path).convert('L') #打开路径文件图像并将其转化为灰度图
    img = img.resize((target_size, target_size)) #缩放到指定大小
    scene = np.array(img, dtype=np.float32) / 255.0

    pattern_gen = HGenerator(target_size) #生成H图案
    #pattern_gen = HGenerator.get_all_patterns(self=target_size)
    #print(pattern_gen)

    #模拟单像素测量
    simulator = Measurement(scene, noise_type, noise_param)
    measurements = simulator.full_measurement(pattern_gen)

    #重建
    reconstructor = HReconstructor(measurements, target_size)
    reconstructed_img = reconstructor.reconstruct_direct()
    reconstructed_img = np.clip(reconstructed_img, 0, 1) #归一化

    if show_plot:
        plt.figure(figsize=(15, 6))
        plt.subplot(1, 3, 1)
        plt.imshow(img, cmap='gray')
        plt.title('original')
        plt.axis('off')

        plt.subplot(1,3,2)
        plt.imshow(simulator.scene, cmap='gray')
        plt.title('Noisy(gaussian)')
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.imshow(reconstructed_img, cmap='gray')
        plt.title('after (Hadamard SPI)')
        plt.axis('off')

        plt.tight_layout()
        plt.show()

    return reconstructed_img

if __name__ == "__main__":
    img_path = "3.jpg"
    result = SPI(img_path, target_size=128)