import numpy as np
from nnunetv2.training.dataloading.base_data_loader import nnUNetDataLoaderBase
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset
import time


class nnUNetDataLoader3D(nnUNetDataLoaderBase):
    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)
        case_properties = []

        for j, i in enumerate(selected_keys):
            force_fg = self.get_do_oversample(j)

            data, seg, properties = self._data.load_case(i)
            case_properties.append(properties)

            shape = data.shape[1:]
            dim = len(shape)
            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties["class_locations"])

            valid_bbox_lbs = [max(0, bbox_lbs[i]) for i in range(dim)]
            valid_bbox_ubs = [min(shape[i], bbox_ubs[i]) for i in range(dim)]

            this_slice = tuple(
                [slice(0, data.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            data = data[this_slice]

            this_slice = tuple(
                [slice(0, seg.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            seg = seg[this_slice]

            padding = [
                (-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0))
                for i in range(dim)
            ]

            data_all[j] = np.pad(data, ((0, 0), *padding), "constant", constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), "constant", constant_values=-1)

        return {
            "data": data_all,
            "seg": seg_all,
            "properties": case_properties,
            "keys": selected_keys,
        }


class nnUNetDataLoader3D_MRCT(nnUNetDataLoaderBase):
    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        case_properties = []

        for j, i in enumerate(selected_keys):
            force_fg = self.get_do_oversample(j)

            data, seg, properties = self._data.load_case(i)
            case_properties.append(properties)

            shape = data.shape[1:]
            dim = len(shape)
            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties["class_locations"])

            valid_bbox_lbs = [max(0, bbox_lbs[i]) for i in range(dim)]
            valid_bbox_ubs = [min(shape[i], bbox_ubs[i]) for i in range(dim)]

            this_slice = tuple(
                [slice(0, data.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            data = data[this_slice]

            this_slice = tuple(
                [slice(0, seg.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            seg = seg[this_slice]

            padding = [
                (-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0))
                for i in range(dim)
            ]

            data_all[j] = np.pad(data, ((0, 0), *padding), "constant", constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), "constant", constant_values=0)

        return {
            "data": data_all,
            "seg": seg_all,
            "properties": case_properties,
            "keys": selected_keys,
        }


class nnUNetDataLoader3D_MRCT_BoneSampling(nnUNetDataLoaderBase):
    # Experimental MRCT loader:
    # 30% bone-centered patches, 70% standard nnUNet sampling.

    BONE_SAMPLING_PROB = 0.30

    HU_MEAN = -900.2532958984375
    HU_STD = 304.92608642578125
    BONE_THRESHOLD_HU = 200.0

    @property
    def BONE_THRESHOLD_NORM(self):
        return (self.BONE_THRESHOLD_HU - self.HU_MEAN) / self.HU_STD

    def get_bbox_mrct_bone_sampling(self, seg, shape, force_fg, class_locations):
        if np.random.rand() < self.BONE_SAMPLING_PROB:
            bone_voxels = np.argwhere(seg[0] > self.BONE_THRESHOLD_NORM)

            if len(bone_voxels) > 0:
                center = bone_voxels[np.random.choice(len(bone_voxels))]

                bbox_lbs = [
                    int(center[d]) - self.patch_size[d] // 2
                    for d in range(len(shape))
                ]

                bbox_ubs = [
                    bbox_lbs[d] + self.patch_size[d]
                    for d in range(len(shape))
                ]

                return bbox_lbs, bbox_ubs

        return self.get_bbox(shape, force_fg, class_locations)

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        case_properties = []

        for j, i in enumerate(selected_keys):
            force_fg = self.get_do_oversample(j)

            data, seg, properties = self._data.load_case(i)
            case_properties.append(properties)

            shape = data.shape[1:]
            dim = len(shape)

            bbox_lbs, bbox_ubs = self.get_bbox_mrct_bone_sampling(
                seg,
                shape,
                force_fg,
                properties["class_locations"],
            )

            valid_bbox_lbs = [max(0, bbox_lbs[i]) for i in range(dim)]
            valid_bbox_ubs = [min(shape[i], bbox_ubs[i]) for i in range(dim)]

            this_slice = tuple(
                [slice(0, data.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            data = data[this_slice]

            this_slice = tuple(
                [slice(0, seg.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            seg = seg[this_slice]

            padding = [
                (-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0))
                for i in range(dim)
            ]

            data_all[j] = np.pad(data, ((0, 0), *padding), "constant", constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), "constant", constant_values=0)

        return {
            "data": data_all,
            "seg": seg_all,
            "properties": case_properties,
            "keys": selected_keys,
        }


class nnUNetDataLoader3D_MRCT_BoneTissueSampling(nnUNetDataLoaderBase):
    # Experimental MRCT loader:
    # 50% bone-centered patches
    # 10% soft-tissue-centered patches
    # 40% standard nnUNet sampling

    BONE_SAMPLING_PROB = 0.50
    TISSUE_SAMPLING_PROB = 0.10

    HU_MEAN = -900.2532958984375
    HU_STD = 304.92608642578125

    BONE_THRESHOLD_HU = 200.0
    TISSUE_LOW_HU = -300.0
    TISSUE_HIGH_HU = 200.0

    @property
    def BONE_THRESHOLD_NORM(self):
        return (self.BONE_THRESHOLD_HU - self.HU_MEAN) / self.HU_STD

    @property
    def TISSUE_LOW_NORM(self):
        return (self.TISSUE_LOW_HU - self.HU_MEAN) / self.HU_STD

    @property
    def TISSUE_HIGH_NORM(self):
        return (self.TISSUE_HIGH_HU - self.HU_MEAN) / self.HU_STD

    def get_bbox_mrct_bone_tissue_sampling(self, seg, shape, force_fg, class_locations):
        r = np.random.rand()

        if r < self.BONE_SAMPLING_PROB:
            candidate_voxels = np.argwhere(seg[0] > self.BONE_THRESHOLD_NORM)

            if len(candidate_voxels) > 0:
                center = candidate_voxels[np.random.choice(len(candidate_voxels))]
                return self._bbox_from_center(center, shape)

        elif r < self.BONE_SAMPLING_PROB + self.TISSUE_SAMPLING_PROB:
            candidate_voxels = np.argwhere(
                (seg[0] > self.TISSUE_LOW_NORM)
                & (seg[0] < self.TISSUE_HIGH_NORM)
            )

            if len(candidate_voxels) > 0:
                center = candidate_voxels[np.random.choice(len(candidate_voxels))]
                return self._bbox_from_center(center, shape)

        return self.get_bbox(shape, force_fg, class_locations)

    def _bbox_from_center(self, center, shape):
        bbox_lbs = [
            int(center[d]) - self.patch_size[d] // 2
            for d in range(len(shape))
        ]

        bbox_ubs = [
            bbox_lbs[d] + self.patch_size[d]
            for d in range(len(shape))
        ]

        return bbox_lbs, bbox_ubs

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        case_properties = []

        for j, i in enumerate(selected_keys):
            force_fg = self.get_do_oversample(j)

            data, seg, properties = self._data.load_case(i)
            case_properties.append(properties)

            shape = data.shape[1:]
            dim = len(shape)

            bbox_lbs, bbox_ubs = self.get_bbox_mrct_bone_tissue_sampling(
                seg,
                shape,
                force_fg,
                properties["class_locations"],
            )

            valid_bbox_lbs = [max(0, bbox_lbs[i]) for i in range(dim)]
            valid_bbox_ubs = [min(shape[i], bbox_ubs[i]) for i in range(dim)]

            this_slice = tuple(
                [slice(0, data.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            data = data[this_slice]

            this_slice = tuple(
                [slice(0, seg.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            seg = seg[this_slice]

            padding = [
                (-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0))
                for i in range(dim)
            ]

            data_all[j] = np.pad(data, ((0, 0), *padding), "constant", constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), "constant", constant_values=0)

        return {
            "data": data_all,
            "seg": seg_all,
            "properties": case_properties,
            "keys": selected_keys,
        }


class nnUNetDataLoader3D_MRCT_mask(nnUNetDataLoaderBase):
    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        mask_all = np.zeros(self.seg_shape, dtype=np.int16)
        case_properties = []

        for j, i in enumerate(selected_keys):
            force_fg = self.get_do_oversample(j)

            data, seg, properties = self._data.load_case(i)
            mask = self._data.load_mask(i)

            case_properties.append(properties)
            shape = data.shape[1:]
            dim = len(shape)

            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties["class_locations"])

            valid_bbox_lbs = [max(0, bbox_lbs[i]) for i in range(dim)]
            valid_bbox_ubs = [min(shape[i], bbox_ubs[i]) for i in range(dim)]

            this_slice = tuple(
                [slice(0, data.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )

            data = data[this_slice]
            seg = seg[this_slice]
            mask = mask[this_slice]

            padding = [
                (-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0))
                for i in range(dim)
            ]

            data_all[j] = np.pad(data, ((0, 0), *padding), "constant", constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), "constant", constant_values=0)
            mask_all[j] = np.pad(mask, ((0, 0), *padding), "constant", constant_values=-1)

        return {
            "data": data_all,
            "seg": seg_all,
            "mask": mask_all,
            "properties": case_properties,
            "keys": selected_keys,
        }



class nnUNetDataLoader3D_MRCT_BoneTissueSamplingPETWeight(nnUNetDataLoader3D_MRCT_BoneTissueSampling):
    # Same 50% bone / 10% tissue / 40% default sampling as nnUNetDataLoader3D_MRCT_BoneTissueSampling.
    # Additionally returns a PET-aware weight patch:
    # batch["pet_weight"] with shape matching batch["seg"].
    #
    # Expected external files:
    #   $PET_WEIGHT_ROOT/sub-XXX/pet_ac_weight.nii.gz
    #
    # Missing PET weight map => zeros, so the trainer's PET multiplier becomes 1.0.

    PET_WEIGHT_ROOT = "/path/to/pet_weight_maps"

    def __init__(self, *args, pet_weight_root=None, **kwargs):
        super().__init__(*args, **kwargs)

        import os
        from pathlib import Path

        self.pet_weight_root = Path(
            pet_weight_root
            if pet_weight_root is not None
            else os.environ.get("PET_WEIGHT_ROOT", self.PET_WEIGHT_ROOT)
        )
        self._pet_weight_cache = {}

    def _infer_subject_id(self, key, properties=None):
        import re

        candidates = [str(key)]

        if properties is not None:
            for field in ["case_identifier", "subject_id", "id", "name"]:
                if field in properties:
                    candidates.append(str(properties[field]))

            if "list_of_data_files" in properties:
                candidates.extend([str(x) for x in properties["list_of_data_files"]])

        for text in candidates:
            m = re.search(r"sub[-_]?(\d{3})", text)
            if m is not None:
                return f"sub-{m.group(1)}"

        for text in candidates:
            m = re.search(r"(\d{3})", text)
            if m is not None:
                return f"sub-{m.group(1)}"

        return None

    def _load_pet_weight_case(self, key, properties, shape):
        import nibabel as nib
        import numpy as np

        subject_id = self._infer_subject_id(key, properties)

        if subject_id is None:
            return np.zeros((1, *shape), dtype=np.float32)

        if subject_id in self._pet_weight_cache:
            arr = self._pet_weight_cache[subject_id]
        else:
            path = self.pet_weight_root / subject_id / "pet_ac_weight.nii.gz"

            if not path.exists():
                arr = None
            else:
                arr = nib.load(str(path)).get_fdata().astype(np.float32)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                arr = np.clip(arr, 0.0, 1.0)

            self._pet_weight_cache[subject_id] = arr

        if arr is None:
            return np.zeros((1, *shape), dtype=np.float32)

        if arr.shape != tuple(shape):
            if arr.shape[::-1] == tuple(shape):
                arr = np.transpose(arr, (2, 1, 0))
            else:
                raise RuntimeError(
                    f"PET weight shape mismatch for {subject_id}: "
                    f"pet_weight={arr.shape}, expected={tuple(shape)}"
                )

        return arr[None].astype(np.float32)

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        pet_weight_all = np.zeros(self.seg_shape, dtype=np.float32)
        case_properties = []

        for j, i in enumerate(selected_keys):
            force_fg = self.get_do_oversample(j)

            data, seg, properties = self._data.load_case(i)
            case_properties.append(properties)

            shape = data.shape[1:]
            dim = len(shape)

            pet_weight = self._load_pet_weight_case(i, properties, shape)

            bbox_lbs, bbox_ubs = self.get_bbox_mrct_bone_tissue_sampling(
                seg,
                shape,
                force_fg,
                properties["class_locations"],
            )

            valid_bbox_lbs = [max(0, bbox_lbs[i]) for i in range(dim)]
            valid_bbox_ubs = [min(shape[i], bbox_ubs[i]) for i in range(dim)]

            this_slice = tuple(
                [slice(0, data.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            data = data[this_slice]

            this_slice = tuple(
                [slice(0, seg.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            seg = seg[this_slice]

            this_slice = tuple(
                [slice(0, pet_weight.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            pet_weight = pet_weight[this_slice]

            padding = [
                (-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0))
                for i in range(dim)
            ]

            data_all[j] = np.pad(data, ((0, 0), *padding), "constant", constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), "constant", constant_values=0)
            pet_weight_all[j] = np.pad(pet_weight, ((0, 0), *padding), "constant", constant_values=0)

        return {
            "data": data_all,
            "seg": seg_all,
            "pet_weight": pet_weight_all,
            "properties": case_properties,
            "keys": selected_keys,
        }


class nnUNetDataLoader3D_MRCT_OrganSeg(nnUNetDataLoader3D_MRCT):
    ORGAN_SEG_ROOT = "/path/to/organ_seg"

    def __init__(self, *args, organ_seg_root=None, **kwargs):
        super().__init__(*args, **kwargs)

        import os
        from pathlib import Path

        self.organ_seg_root = Path(
            organ_seg_root
            if organ_seg_root is not None
            else os.environ.get("ORGAN_SEG_ROOT", self.ORGAN_SEG_ROOT)
        )
        self._organ_seg_cache = {}

    def _infer_subject_id(self, key, properties=None):
        import re

        candidates = [str(key)]

        if properties is not None:
            for field in ["case_identifier", "subject_id", "id", "name"]:
                if field in properties:
                    candidates.append(str(properties[field]))

            if "list_of_data_files" in properties:
                candidates.extend([str(x) for x in properties["list_of_data_files"]])

        for text in candidates:
            m = re.search(r"sub[-_]?(\d{3})", text)
            if m is not None:
                return f"sub-{m.group(1)}"

        for text in candidates:
            m = re.search(r"(\d{3})", text)
            if m is not None:
                return f"sub-{m.group(1)}"

        return None

    def _load_organ_seg_case(self, key, properties, shape):
        import nibabel as nib
        import numpy as np

        subject_id = self._infer_subject_id(key, properties)

        if subject_id is None:
            return np.zeros((1, *shape), dtype=np.float32)

        if subject_id in self._organ_seg_cache:
            arr = self._organ_seg_cache[subject_id]
        else:
            path = self.organ_seg_root / subject_id / "ct-label" / "organ_seg.nii.gz"

            if not path.exists():
                arr = None
            else:
                arr = nib.load(str(path)).get_fdata().astype(np.float32)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

            self._organ_seg_cache[subject_id] = arr

        if arr is None:
            return np.zeros((1, *shape), dtype=np.float32)

        if arr.shape != tuple(shape):
            if arr.shape[::-1] == tuple(shape):
                arr = np.transpose(arr, (2, 1, 0))
            else:
                raise RuntimeError(
                    f"Organ seg shape mismatch for {subject_id}: "
                    f"organ_seg={arr.shape}, expected={tuple(shape)}"
                )

        return arr[None].astype(np.float32)

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        organ_seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        case_properties = []

        for j, i in enumerate(selected_keys):
            force_fg = self.get_do_oversample(j)

            data, seg, properties = self._data.load_case(i)
            case_properties.append(properties)

            shape = data.shape[1:]
            dim = len(shape)

            organ_seg = self._load_organ_seg_case(i, properties, shape)

            bbox_lbs, bbox_ubs = self.get_bbox(
                shape,
                force_fg,
                properties["class_locations"],
            )

            valid_bbox_lbs = [max(0, bbox_lbs[i]) for i in range(dim)]
            valid_bbox_ubs = [min(shape[i], bbox_ubs[i]) for i in range(dim)]

            data_slice = tuple(
                [slice(0, data.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            seg_slice = tuple(
                [slice(0, seg.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            organ_slice = tuple(
                [slice(0, organ_seg.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )

            data = data[data_slice]
            seg = seg[seg_slice]
            organ_seg = organ_seg[organ_slice]

            padding = [
                (-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0))
                for i in range(dim)
            ]

            data_all[j] = np.pad(data, ((0, 0), *padding), "constant", constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), "constant", constant_values=0)
            organ_seg_all[j] = np.pad(organ_seg, ((0, 0), *padding), "constant", constant_values=0)

        return {
            "data": data_all,
            "seg": seg_all,
            "organ_seg": organ_seg_all,
            "properties": case_properties,
            "keys": selected_keys,
        }


class nnUNetDataLoader3D_MRCT_BoneTissueSamplingOrganSeg(nnUNetDataLoader3D_MRCT_BoneTissueSampling):
    ORGAN_SEG_ROOT = "/path/to/organ_seg"

    def __init__(self, *args, organ_seg_root=None, **kwargs):
        super().__init__(*args, **kwargs)

        import os
        from pathlib import Path

        self.organ_seg_root = Path(
            organ_seg_root
            if organ_seg_root is not None
            else os.environ.get("ORGAN_SEG_ROOT", self.ORGAN_SEG_ROOT)
        )
        self._organ_seg_cache = {}

    def _infer_subject_id(self, key, properties=None):
        return nnUNetDataLoader3D_MRCT_OrganSeg._infer_subject_id(self, key, properties)

    def _load_organ_seg_case(self, key, properties, shape):
        return nnUNetDataLoader3D_MRCT_OrganSeg._load_organ_seg_case(self, key, properties, shape)

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        organ_seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        case_properties = []

        for j, i in enumerate(selected_keys):
            force_fg = self.get_do_oversample(j)

            data, seg, properties = self._data.load_case(i)
            case_properties.append(properties)

            shape = data.shape[1:]
            dim = len(shape)

            organ_seg = self._load_organ_seg_case(i, properties, shape)

            bbox_lbs, bbox_ubs = self.get_bbox_mrct_bone_tissue_sampling(
                seg,
                shape,
                force_fg,
                properties["class_locations"],
            )

            valid_bbox_lbs = [max(0, bbox_lbs[i]) for i in range(dim)]
            valid_bbox_ubs = [min(shape[i], bbox_ubs[i]) for i in range(dim)]

            data_slice = tuple(
                [slice(0, data.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            seg_slice = tuple(
                [slice(0, seg.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            organ_slice = tuple(
                [slice(0, organ_seg.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )

            data = data[data_slice]
            seg = seg[seg_slice]
            organ_seg = organ_seg[organ_slice]

            padding = [
                (-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0))
                for i in range(dim)
            ]

            data_all[j] = np.pad(data, ((0, 0), *padding), "constant", constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), "constant", constant_values=0)
            organ_seg_all[j] = np.pad(organ_seg, ((0, 0), *padding), "constant", constant_values=0)

        return {
            "data": data_all,
            "seg": seg_all,
            "organ_seg": organ_seg_all,
            "properties": case_properties,
            "keys": selected_keys,
        }


class nnUNetDataLoader3D_MRCT_BoneTissueSkullSamplingOrganSeg(
    nnUNetDataLoader3D_MRCT_BoneTissueSamplingOrganSeg
):
    # Same organ_seg passthrough as the parent, but ADDS skull-centered sampling so the
    # skull-structure loss fires far more often (skull is head-only and was rarely sampled
    # by bone/tissue sampling alone). SKULL_SAMPLING_PROB of patches are centered on
    # organ_seg==91 (skull); the rest fall through to bone(0.5)/tissue(0.1)/default.
    SKULL_SAMPLING_PROB = 0.30
    SKULL_LABEL = 91

    def _bbox_skull_or_bonetissue(self, seg, organ_seg, shape, force_fg, class_locations):
        if np.random.rand() < self.SKULL_SAMPLING_PROB:
            skull_voxels = np.argwhere(organ_seg[0] == self.SKULL_LABEL)
            if len(skull_voxels) > 0:
                center = skull_voxels[np.random.choice(len(skull_voxels))]
                return self._bbox_from_center(center, shape)
        return self.get_bbox_mrct_bone_tissue_sampling(seg, shape, force_fg, class_locations)

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        organ_seg_all = np.zeros(self.seg_shape, dtype=np.float32)
        case_properties = []

        for j, i in enumerate(selected_keys):
            force_fg = self.get_do_oversample(j)
            data, seg, properties = self._data.load_case(i)
            case_properties.append(properties)
            shape = data.shape[1:]
            dim = len(shape)
            organ_seg = self._load_organ_seg_case(i, properties, shape)

            bbox_lbs, bbox_ubs = self._bbox_skull_or_bonetissue(
                seg, organ_seg, shape, force_fg, properties["class_locations"],
            )

            valid_bbox_lbs = [max(0, bbox_lbs[d]) for d in range(dim)]
            valid_bbox_ubs = [min(shape[d], bbox_ubs[d]) for d in range(dim)]
            data_slice = tuple([slice(0, data.shape[0])] + [slice(a, b) for a, b in zip(valid_bbox_lbs, valid_bbox_ubs)])
            seg_slice = tuple([slice(0, seg.shape[0])] + [slice(a, b) for a, b in zip(valid_bbox_lbs, valid_bbox_ubs)])
            organ_slice = tuple([slice(0, organ_seg.shape[0])] + [slice(a, b) for a, b in zip(valid_bbox_lbs, valid_bbox_ubs)])
            data = data[data_slice]; seg = seg[seg_slice]; organ_seg = organ_seg[organ_slice]
            padding = [(-min(0, bbox_lbs[d]), max(bbox_ubs[d] - shape[d], 0)) for d in range(dim)]
            data_all[j] = np.pad(data, ((0, 0), *padding), "constant", constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), "constant", constant_values=0)
            organ_seg_all[j] = np.pad(organ_seg, ((0, 0), *padding), "constant", constant_values=0)

        return {
            "data": data_all, "seg": seg_all, "organ_seg": organ_seg_all,
            "properties": case_properties, "keys": selected_keys,
        }


class nnUNetDataLoader3D_MRCT_BoneTissueSkullOrganBiasSamplingOrganSeg(
    nnUNetDataLoader3D_MRCT_BoneTissueSkullSamplingOrganSeg
):
    # Adds ORGAN-BIAS-organ-centered patches on top of the skull loader, to push the
    # PET Organ-Bias metric (2026-07-30). The metric scores mean-SUV MARE over 8 organs;
    # of those, 5 live in organ_seg and 4 are reachable+useful here (BRAIN(90) dropped:
    # it is already inside the 30%->25.5% skull-centered patches). muscle/adipose/extremities
    # come from tissue_seg/body_seg (not loaded in training) and are partly covered by the
    # existing tissue-band (-300..200 HU) sampling.
    #
    # Sampling is ORGAN-UNIFORM (pick a present organ, then a voxel in it) — NOT voxel-uniform
    # over the union — so small, actually-biased organs (pancreas ~15k, spleen ~28k voxels)
    # get sampled as often as liver/heart, matching the metric's equal per-organ weighting.
    #
    # Effective split (Option B, proportional cut of 15% off the champion's 30/35/7/28):
    #   skull 25.5% | organ-bias 15% | bone 29.75% | tissue 5.95% | default(nnU) 23.8%
    # Achieved by: SKULL_SAMPLING_PROB 0.30->0.255, a 0.15 organ-bias band, and delegating the
    # remaining 0.595 to the inherited bone/tissue/default(0.5/0.1/0.4) split -> every category
    # scales by 0.85 == exactly proportional. Champion skull loader is untouched/reusable.
    SKULL_SAMPLING_PROB = 0.255
    ORGANBIAS_SAMPLING_PROB = 0.15
    # organ_seg labels: liver(5), spleen(1), heart(51), pancreas(7). brain(90) dropped.
    ORGANBIAS_LABELS = (5, 1, 51, 7)

    def _bbox_skull_or_bonetissue(self, seg, organ_seg, shape, force_fg, class_locations):
        r = np.random.rand()
        # skull band [0, 0.255)
        if r < self.SKULL_SAMPLING_PROB:
            skull_voxels = np.argwhere(organ_seg[0] == self.SKULL_LABEL)
            if len(skull_voxels) > 0:
                center = skull_voxels[np.random.choice(len(skull_voxels))]
                return self._bbox_from_center(center, shape)
            return self.get_bbox_mrct_bone_tissue_sampling(seg, shape, force_fg, class_locations)
        # organ-bias band [0.255, 0.405)
        if r < self.SKULL_SAMPLING_PROB + self.ORGANBIAS_SAMPLING_PROB:
            present = [lbl for lbl in self.ORGANBIAS_LABELS if np.any(organ_seg[0] == lbl)]
            if present:
                lbl = present[np.random.randint(len(present))]
                voxels = np.argwhere(organ_seg[0] == lbl)
                center = voxels[np.random.choice(len(voxels))]
                return self._bbox_from_center(center, shape)
            return self.get_bbox_mrct_bone_tissue_sampling(seg, shape, force_fg, class_locations)
        # remainder [0.405, 1.0) -> inherited bone/tissue/default split
        return self.get_bbox_mrct_bone_tissue_sampling(seg, shape, force_fg, class_locations)
