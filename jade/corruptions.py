"""Deterministic input degradations used as hard-input conditions."""
import cv2
import numpy as np

CONDITIONS = ("clean", "night", "blur")


def night(img, seed):
    """Low light with sensor noise: linear gain 0.35, gamma 1.4, Gaussian noise sigma 0.04."""
    rng = np.random.default_rng(seed)
    x = (img.astype(np.float32) / 255.0) ** 1.4 * 0.35
    x += rng.normal(0, 0.04, x.shape).astype(np.float32)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def blur(img, seed, k=11):
    """Horizontal motion blur (ego-motion proxy) with a k-pixel kernel."""
    ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_REFLECT)


def apply(img, cond, seed):
    if cond == "clean":
        return img
    if cond not in ("night", "blur"):
        raise ValueError(f"unknown input condition {cond!r}; expected one of {CONDITIONS}")
    return {"night": night, "blur": blur}[cond](img, seed)
