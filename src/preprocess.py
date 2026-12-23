import cv2
import numpy as np

from src import config


def to_gray(frame):
    """Renkli kareyi gri tonlamaya çevirir."""
    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray  

def blur(gray):
    """Gri resmi bulaniklastirarak kucuk gurultuleri yok eder."""
    size = config.BLUR_KERNEL
    blurred=cv2.GaussianBlur(gray,(size,size),0)
    return blurred

def threshold(blurred):
    """Detayları beyaz, düz alanları siyah yapar."""
    binary = cv2.adaptiveThreshold(blurred,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,
                                   config.ADAPTIVE_BLOCK_SIZE,config.ADAPTIVE_C)
    return binary 

def dynamic_threshold(blurred):
    """Like threshold(), but the limit follows the local brightness.

    A pixel becomes white when it is 15% darker than the average of its
    neighbourhood. A percentage keeps working when the whole scene gets
    darker or brighter; the fixed C of threshold() does not.
    """
    size = config.DYNAMIC_MEAN_KERNEL
    mean = cv2.GaussianBlur(blurred, (size, size), 0)
    # int16 so that "mean - pixel" can be negative (uint8 would wrap around)
    diff = mean.astype(np.int16) - blurred.astype(np.int16)
    limit = np.maximum(mean.astype(np.float32) * config.DYNAMIC_CONTRAST,
                       config.DYNAMIC_MIN_DIFF)
    binary = (diff > limit).astype(np.uint8) * 255
    return binary

def process_frame(frame, method=config.DEFAULT_METHOD):
    """uc istasyonu sırayla çalıştırır: gri -> bulanik -> siyah-beyaz

    method: "classic" (Week 2 adaptive threshold) or "dynamic" (Week 5).
    """
    if method not in config.METHODS:
        raise ValueError(f"Unknown method '{method}'. Use one of: "
                         f"{', '.join(config.METHODS)}")
    gray= to_gray(frame)
    blurred=blur(gray)
    if method == "classic":
        binary = threshold(blurred)
    else:
        binary = dynamic_threshold(blurred)
    return binary
