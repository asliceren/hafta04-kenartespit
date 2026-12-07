import time
import cv2
import numpy as np

image = cv2.imread("duvar.jpg", cv2.IMREAD_GRAYSCALE)
if image is None:
    print("Hata: 'duvar.jpg' bulunamadi!")
    exit()

tekrar = 100

def sure_olc(fonk, *args):
    baslangic = time.perf_counter()
    for _ in range(tekrar):
        cikti = fonk(*args)
    bitis = time.perf_counter()
    return cikti, ((bitis - baslangic) / tekrar) * 1000

canny_kenar, canny_sure = sure_olc(cv2.Canny, image, 100, 200)

def calistir_prewitt(img):
    blurry = cv2.GaussianBlur(img, (3, 3), 1.0)
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    gx = cv2.filter2D(blurry, cv2.CV_32F, kx)
    gy = cv2.filter2D(blurry, cv2.CV_32F, ky)
    return cv2.magnitude(gx, gy)

prewitt_kenar, prewitt_sure = sure_olc(calistir_prewitt, image)

def calistir_sobel(img):
    blurry = cv2.GaussianBlur(img, (3, 3), 1.0)
    gx = cv2.Sobel(blurry, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurry, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)

sobel_kenar, sobel_sure = sure_olc(calistir_sobel, image)

def calistir_laplacian(img):
    blurry = cv2.GaussianBlur(img, (3, 3), 1.0)
    return cv2.Laplacian(blurry, cv2.CV_32F, ksize=3)

laplacian_kenar, laplacian_sure = sure_olc(calistir_laplacian, image)

k = 7 // 2
y, x = np.ogrid[-k:k+1, -k:k+1]
r2 = x**2 + y**2
kernel_log = -(1.0 - (r2 / (2.0 * 1.4**2))) * np.exp(-r2 / (2.0 * 1.4**2))
kernel_log -= kernel_log.mean()
kernel_log = kernel_log.astype(np.float32)

def calistir_log(img):
    return cv2.filter2D(img, cv2.CV_32F, kernel_log)

log_kenar, log_sure = sure_olc(calistir_log, image)

cv2.imwrite("cikti_canny.jpg", canny_kenar)

print(f"Canny Ortalama Sure     : {canny_sure:.4f} ms")
print(f"Sobel Ortalama Sure     : {sobel_sure:.4f} ms")
print(f"Prewitt Ortalama Sure   : {prewitt_sure:.4f} ms")
print(f"Laplacian Ortalama Sure : {laplacian_sure:.4f} ms")
print(f"7x7 LoG Ortalama Sure   : {log_sure:.4f} ms")

cv2.imshow("Canny Kenar Tespiti", canny_kenar)
cv2.waitKey(0)
cv2.destroyAllWindows()
