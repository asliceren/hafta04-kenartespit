
import cv2
import numpy as np

image = cv2.imread("duvar.jpg", cv2.IMREAD_GRAYSCALE)
if image is None:
    print("Hata: 'duvar.jpg' bulunamadi!")
    exit()

def log_kernel_olustur(boyut=7, sigma=1.0):
    k = boyut // 2
    y, x = np.ogrid[-k:k+1, -k:k+1]
    payda = 2.0 * sigma**2
    r2 = x**2 + y**2
    kernel = -(1.0 - (r2 / payda)) * np.exp(-r2 / payda)
    kernel -= kernel.mean()
    return kernel.astype(np.float32)

kernel_log_7x7 = log_kernel_olustur(7, sigma=1.4)

blurry_image = cv2.GaussianBlur(image, (3, 3), sigmaX=1.0)

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)

laplacian_3x3 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)

def gradyan_genligi(img, kx, ky):
    gx = cv2.filter2D(img, cv2.CV_32F, kx)
    gy = cv2.filter2D(img, cv2.CV_32F, ky)
    mag = cv2.magnitude(gx, gy)
    return np.clip(mag, 0, 255).astype(np.uint8)

log_sonuc = cv2.filter2D(image, cv2.CV_32F, kernel_log_7x7)
log_sonuc = np.clip(np.abs(log_sonuc) * 5.0, 0, 255).astype(np.uint8)

sobel_ham = gradyan_genligi(image, sobel_x, sobel_y)
sobel_gauss = gradyan_genligi(blurry_image, sobel_x, sobel_y)

prewitt_ham = gradyan_genligi(image, prewitt_x, prewitt_y)
prewitt_gauss = gradyan_genligi(blurry_image, prewitt_x, prewitt_y)

lap_ham = cv2.filter2D(image, cv2.CV_32F, laplacian_3x3)
lap_ham = np.clip(np.abs(lap_ham) * 3.0, 0, 255).astype(np.uint8)

lap_gauss = cv2.filter2D(blurry_image, cv2.CV_32F, laplacian_3x3)
lap_gauss = np.clip(np.abs(lap_gauss) * 3.0, 0, 255).astype(np.uint8)

cv2.imwrite("cikti_7x7_log.jpg", log_sonuc)
cv2.imwrite("cikti_sobel_ham.jpg", sobel_ham)
cv2.imwrite("cikti_sobel_gauss.jpg", sobel_gauss)
cv2.imwrite("cikti_prewitt_ham.jpg", prewitt_ham)
cv2.imwrite("cikti_prewitt_gauss.jpg", prewitt_gauss)
cv2.imwrite("cikti_laplacian_ham.jpg", lap_ham)
cv2.imwrite("cikti_laplacian_gauss.jpg", lap_gauss)

cv2.imshow("7x7 Laplacian of Gaussian (LoG)", log_sonuc)
cv2.imshow("Sobel (Gauss ile)", sobel_gauss)
cv2.imshow("Laplacian Ham (Gurultulu)", lap_ham)
cv2.imshow("Laplacian (Gauss ile)", lap_gauss)

cv2.waitKey(0)
cv2.destroyAllWindows()

