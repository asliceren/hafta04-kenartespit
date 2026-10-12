
import cv2
import numpy as np

image = cv2.imread("duvar.jpg", cv2.IMREAD_GRAYSCALE)
if image is None:
    print("Hata: 'duvar.jpg' dosyasi bulunamadi!")
    exit()

h, w = image.shape

blurry_image = cv2.GaussianBlur(image, (3, 3), sigmaX=1.0)

laplacian_kernel = np.array([
    [ 0,  1,  0],
    [ 1, -4,  1],
    [ 0,  1,  0]
], dtype=np.float32)

opencv_laplacian = cv2.filter2D(blurry_image, -1, laplacian_kernel)
cv2.imwrite("laplacian_opencv.jpg", opencv_laplacian)

manuel_laplacian = np.zeros((h, w), dtype=np.uint8)
blurry_float = blurry_image.astype(np.float32)

for y in range(1, h - 1):
    for x in range(1, w - 1):
        komsuluk = blurry_float[y - 1:y + 2, x - 1:x + 2]
        deger = np.sum(komsuluk * laplacian_kernel)
        manuel_laplacian[y, x] = int(np.clip(abs(deger), 0, 255))

cv2.imwrite("laplacian_manuel.jpg", manuel_laplacian)

cv2.imshow("1. Orijinal Resim", image)
cv2.imshow("2. Gauss Yumusatilmis", blurry_image)
cv2.imshow("3. Manuel Laplacian Kenar", manuel_laplacian)

cv2.waitKey(0)
cv2.destroyAllWindows()
