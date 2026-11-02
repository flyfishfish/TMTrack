# Add GTOT dataset

import os
import numpy as np
from PIL import Image, UnidentifiedImageError

from trackit.datasets.common.seed import BaseSeed
from trackit.datasets.MMOT.constructor import MultiModalObjectTrackingDatasetConstructor


_IMAGE_FILE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


class GTOT_Seed(BaseSeed):
    def __init__(self, root_path: str = None):
        if root_path is None:
            # get the path from `consts.yaml` file
            root_path = self.get_path_from_config('GTOT_PATH')

        super(GTOT_Seed, self).__init__(
            'GTOT',  # dataset name
            root_path,  # dataset root path
        )

    def construct(self, constructor: MultiModalObjectTrackingDatasetConstructor):
        with open(os.path.join(self.root_path, 'gtot.txt')) as f:
            sequence_names = f.read().splitlines()

        # Set the total number of sequences (Optional, for progress bar)
        constructor.set_total_number_of_sequences(len(sequence_names))

        # GTOT groundTruth_v/i files are stored as left-top-right-bottom boxes.
        constructor.set_bounding_box_format('XYXY')

        for sequence_name in sequence_names:
            with constructor.new_sequence() as sequence_constructor:
                sequence_constructor.set_name(sequence_name)

                sequence_path = os.path.join(self.root_path, sequence_name)
                boxes_path = self._resolve_boxes_path(sequence_path)
                frames_path_v = os.path.join(sequence_path, 'v')
                frames_path_i = os.path.join(sequence_path, 'i')

                boxes = self._load_boxes(boxes_path)

                frame_ids_v = _list_frame_files(frames_path_v)
                frame_ids_i = _list_frame_files(frames_path_i)

                frame_size_v = self._safe_imsize(os.path.join(frames_path_v, frame_ids_v[0]))
                frame_size_i = self._safe_imsize(os.path.join(frames_path_i, frame_ids_i[0]))

                for frame_id_v, frame_id_i, box in zip(frame_ids_v, frame_ids_i, boxes):
                    # frame_path: the path of the frame image,
                    # assuming the frame image is named as 0001.jpg, 0002.jpg, ...

                    frame_path_v = os.path.join(frames_path_v, frame_id_v)
                    frame_path_i = os.path.join(frames_path_i, frame_id_i)

                    with sequence_constructor.new_frame() as frame_constructor:
                        # set the frame path and image size
                        # image_size is optional (will be read from the image if not provided)
                        frame_constructor.set_path((frame_path_v, frame_path_i), (frame_size_v, frame_size_i))
                        # set the bounding box
                        # validity is optional (False for fully occluded or out-of-view or not annotated)
                        frame_constructor.set_bounding_box(box, validity=True)

    @staticmethod
    def _safe_imsize(img_path):
        try:
            with Image.open(img_path) as img:
                return img.size
        except (FileNotFoundError, UnidentifiedImageError):
            return None

    @staticmethod
    def _resolve_boxes_path(sequence_path):
        candidates = (
            'groundTruth_i.txt',
            'groundtruth_i.txt',
            'groundTruth_v.txt',
            'groundtruth_v.txt',
        )
        for file_name in candidates:
            boxes_path = os.path.join(sequence_path, file_name)
            if os.path.isfile(boxes_path):
                return boxes_path
        raise FileNotFoundError(
            'GTOT annotation file not found in {}. Tried: {}'.format(
                sequence_path, ', '.join(candidates)
            )
        )

    @staticmethod
    def _load_boxes(boxes_path):
        boxes = []
        with open(boxes_path, encoding='utf-8-sig') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                values = line.replace(',', ' ').split()
                boxes.append([float(value) for value in values[:4]])
        if not boxes:
            raise ValueError('no boxes found in {}'.format(boxes_path))
        return np.asarray(boxes, dtype=np.float32)


def _list_frame_files(frames_path):
    frame_ids = []
    for frame_id in sorted(os.listdir(frames_path)):
        frame_path = os.path.join(frames_path, frame_id)
        if not os.path.isfile(frame_path):
            continue
        if os.path.splitext(frame_id)[1].lower() not in _IMAGE_FILE_EXTENSIONS:
            continue
        frame_ids.append(frame_id)
    assert len(frame_ids) > 0, f'no frame image files found in {frames_path}'
    return frame_ids
