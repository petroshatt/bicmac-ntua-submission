from abc import ABC, abstractmethod
from typing import Type

import numpy as np
from numpy import number


DEBUG_NORMALIZATION = True


def _debug_print(name, image, extra=None):
    if not DEBUG_NORMALIZATION:
        return

    print("\n" + "=" * 80)
    print(f"[DEBUG NORMALIZATION] {name}")
    print(f"shape: {image.shape}")
    print(f"dtype: {image.dtype}")
    print(f"min/max: {float(np.min(image)):.6f} / {float(np.max(image)):.6f}")
    print(f"mean/std: {float(np.mean(image)):.6f} / {float(np.std(image)):.6f}")

    if extra is not None:
        for k, v in extra.items():
            print(f"{k}: {v}")

    print("=" * 80 + "\n")


class ImageNormalization(ABC):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = None

    def __init__(
        self,
        use_mask_for_norm: bool = None,
        intensityproperties: dict = None,
        target_dtype: Type[number] = np.float32,
    ):
        assert use_mask_for_norm is None or isinstance(use_mask_for_norm, bool)
        self.use_mask_for_norm = use_mask_for_norm
        assert isinstance(intensityproperties, dict)
        self.intensityproperties = intensityproperties
        self.target_dtype = target_dtype

    @abstractmethod
    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        pass


class ZScoreNormalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = True

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        image = image.astype(self.target_dtype, copy=False)

        if self.use_mask_for_norm is not None and self.use_mask_for_norm:
            mask = seg >= 0
            mean = image[mask].mean()
            std = image[mask].std()

            _debug_print(
                "ZScoreNormalization MASKED",
                image,
                {
                    "use_mask_for_norm": self.use_mask_for_norm,
                    "mask_voxels": int(mask.sum()),
                    "mean_used": float(mean),
                    "std_used": float(std),
                },
            )

            image[mask] = (image[mask] - mean) / max(std, 1e-8)

        else:
            mean = image.mean()
            std = image.std()

            _debug_print(
                "ZScoreNormalization UNMASKED / PER-CASE",
                image,
                {
                    "use_mask_for_norm": self.use_mask_for_norm,
                    "mean_used": float(mean),
                    "std_used": float(std),
                },
            )

            image -= mean
            image /= max(std, 1e-8)

        _debug_print("ZScoreNormalization OUTPUT", image)

        return image


class CTNormalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        assert self.intensityproperties is not None, "CTNormalization requires intensity properties"

        mean_intensity = self.intensityproperties["mean"]
        std_intensity = self.intensityproperties["std"]
        lower_bound = self.intensityproperties["percentile_00_5"]
        upper_bound = self.intensityproperties["percentile_99_5"]

        image = image.astype(self.target_dtype, copy=False)

        _debug_print(
            "CTNormalization INPUT / DATASET-STATS",
            image,
            {
                "dataset_mean_used": float(mean_intensity),
                "dataset_std_used": float(std_intensity),
                "lower_clip_percentile_00_5": float(lower_bound),
                "upper_clip_percentile_99_5": float(upper_bound),
            },
        )

        np.clip(image, lower_bound, upper_bound, out=image)
        image -= mean_intensity
        image /= max(std_intensity, 1e-8)

        _debug_print("CTNormalization OUTPUT", image)

        return image


class CTNormalization_noclip(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        assert self.intensityproperties is not None, "CTNormalization requires intensity properties"

        mean_intensity = self.intensityproperties["mean"]
        std_intensity = self.intensityproperties["std"]

        image = image.astype(self.target_dtype, copy=False)

        _debug_print(
            "CTNormalization_noclip INPUT / DATASET-STATS",
            image,
            {
                "dataset_mean_used": float(mean_intensity),
                "dataset_std_used": float(std_intensity),
            },
        )

        image -= mean_intensity
        image /= max(std_intensity, 1e-8)

        _debug_print("CTNormalization_noclip OUTPUT", image)

        return image


class CTNormalization_clip(ImageNormalization):
    _min = -1024
    _max = 3071
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        assert self.intensityproperties is not None, "CTNormalization requires intensity properties"

        mean_intensity = self.intensityproperties["mean"]
        std_intensity = self.intensityproperties["std"]

        image = image.astype(self.target_dtype, copy=False)

        _debug_print(
            "CTNormalization_clip INPUT / FIXED-CLIP",
            image,
            {
                "dataset_mean_used": float(mean_intensity),
                "dataset_std_used": float(std_intensity),
                "fixed_clip_min": self._min,
                "fixed_clip_max": self._max,
            },
        )

        np.clip(image, self._min, self._max, out=image)
        image -= mean_intensity
        image /= max(std_intensity, 1e-8)

        _debug_print("CTNormalization_clip OUTPUT", image)

        return image


class CTtanh(ImageNormalization):
    _min = -1000
    _max = 2000
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        image = image.astype(self.target_dtype, copy=False)

        _debug_print(
            "CTtanh INPUT",
            image,
            {
                "clip_min": self._min,
                "clip_max": self._max,
                "output_range": "[-1, 1]",
            },
        )

        np.clip(image, self._min, self._max, out=image)
        image -= self._min
        image /= self._max - self._min
        image = (image * 2.0) - 1.0

        _debug_print("CTtanh OUTPUT", image)

        return image


class MRtanh(ImageNormalization):
    sigma = 3.0

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        image = image.astype(self.target_dtype, copy=False)

        _debug_print(
            "MRtanh INPUT",
            image,
            {
                "sigma": self.sigma,
                "output_range": "[-1, 1]",
            },
        )

        image = (image - np.mean(image)) / np.std(image)
        image[image < -self.sigma] = -self.sigma
        image[image > self.sigma] = self.sigma
        image = image - np.min(image)
        image = image / np.max(image)
        image = 2.0 * image - 1.0

        _debug_print("MRtanh OUTPUT", image)

        return image


class NoNormalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        _debug_print("NoNormalization", image)
        return image.astype(self.target_dtype, copy=False)


class RescaleTo01Normalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        image = image.astype(self.target_dtype, copy=False)

        _debug_print("RescaleTo01Normalization INPUT", image)

        image -= image.min()
        image /= np.clip(image.max(), a_min=1e-8, a_max=None)

        _debug_print("RescaleTo01Normalization OUTPUT", image)

        return image


class RGBTo01Normalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        assert image.min() >= 0, (
            "RGB images are uint 8, but pixel values smaller than 0 were found."
        )
        assert image.max() <= 255, (
            "RGB images are uint 8, but pixel values greater than 255 were found."
        )

        _debug_print("RGBTo01Normalization INPUT", image)

        image = image.astype(self.target_dtype, copy=False)
        image /= 255.0

        _debug_print("RGBTo01Normalization OUTPUT", image)

        return image