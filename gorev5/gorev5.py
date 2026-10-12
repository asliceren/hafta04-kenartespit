import cv2
import numpy as np

image = cv2.imread("ornek_resim.jpg", cv2.IMREAD_GRAYSCALE)
if image is None:
    print("Hata: Resim bulunamadi!")
    exit()

h, w = image.shape

dikey_kernel = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
], dtype=np.float32)

ortalama_kernel = np.ones((3, 3), dtype=np.float32) / 9.0

opencv_dikey = cv2.filter2D(image, -1, dikey_kernel)
opencv_ortalama = cv2.blur(image, (3, 3))

cv2.imwrite("dikey_opencv.jpg", opencv_dikey)
cv2.imwrite("ortalama_opencv.jpg", opencv_ortalama)

manuel_dikey = np.zeros((h, w), dtype=np.uint8)
manuel_ortalama = np.zeros((h, w), dtype=np.uint8)

for y in range(1, h - 1):
    for x in range(1, w - 1):
        komsuluk = image[y - 1:y + 2, x - 1:x + 2].astype(np.float32)

        deger_dikey = np.sum(komsuluk * dikey_kernel)
        manuel_dikey[y, x] = int(np.clip(abs(deger_dikey), 0, 255))

        deger_ortalama = np.sum(komsuluk) // 9
        manuel_ortalama[y, x] = int(deger_ortalama)

manuel_ortalama[0, :] = image[0, :]
manuel_ortalama[h - 1, :] = image[h - 1, :]
manuel_ortalama[:, 0] = image[:, 0]
manuel_ortalama[:, w - 1] = image[:, w - 1]

cv2.imwrite("dikey_manuel.jpg", manuel_dikey)
cv2.imwrite("ortalama_manuel.jpg", manuel_ortalama)

cv2.imshow("1. Orijinal Resim", image)
cv2.imshow("2. Manuel 3x3 Ortalama (Blur)", manuel_ortalama)
cv2.imshow("3. Manuel 3x3 Dikey Kenar", manuel_dikey)

cv2.waitKey(0)
cv2.destroyAllWindows()
