# Add support for RGB-T data visualization

import numpy as np
import torch
import os
import cv2
from typing import Optional
from trackit.core.operator.numpy.bbox.rasterize import bbox_rasterize
from trackit.core.operator.numpy.bbox.utility.image import bbox_clip_to_image_boundary_
from trackit.core.operator.numpy.bbox.validity import bbox_is_valid
from trackit.core.utils.siamfc_cropping import apply_siamfc_cropping_to_boxes
from trackit.core.runtime.context.task import get_current_task_context
from trackit.miscellanies.image.io import write_image
from trackit.miscellanies.image.draw import draw_box_on_image_


def visualize_tracking_result(dataset_name: str, track_name: str, frame_index: int,
                              template: torch.Tensor,
                              search_region: torch.Tensor,
                              online_template: torch.Tensor,
                              predicted_box: np.ndarray,
                              predicted_mask: Optional[np.ndarray],
                              predicted_mask_on_full_search_image: Optional[np.ndarray],
                              score_map: Optional[np.ndarray] = None,
                              last_attention_map: Optional[np.ndarray] = None,
                              gt_box: Optional[np.ndarray] = None,
                              template_gt_box: Optional[np.ndarray] = None):
    if not should_visualize_frame(track_name, frame_index):
        return

    output_path = get_current_task_context().get_current_epoch_output_path()
    if output_path is None:
        return
    output_path = os.path.join(output_path, 'tracking_result_visualization', track_name)
    os.makedirs(output_path, exist_ok=True)
    output_image_path = os.path.join(output_path, f'{dataset_name}_{frame_index}.png')

    template = denormalize_image(template)
    online_template = denormalize_image(online_template)

    search_region = search_region.permute(1, 2, 0).to(torch.uint8).cpu().numpy(force=True)
    template = template.to(torch.uint8).cpu().numpy(force=True)
    online_template = online_template.to(torch.uint8).cpu().numpy(force=True)

    search_region_rgb = search_region[:, :, :3]
    template_rgb = template[:, :, :3]
    online_template_rgb = online_template[:, :, :3]
    search_region_tir = make_display_tir(search_region[:, :, 3:6])
    template_tir = make_display_tir(template[:, :, 3:6])

    search_region = search_region_rgb.copy()
    template = template_rgb.copy()
    online_template = online_template_rgb.copy()
    search_region_for_response = search_region_rgb.copy()

    if predicted_box is not None:
        draw_box_on_image_(search_region, predicted_box, color=(0, 255, 0), thickness=2)

    output_image = np.hstack([search_region, np.vstack([template, online_template])])

    write_image(output_image, output_image_path)

    if score_map is not None:
        heatmap_image_path = os.path.join(output_path, f'{dataset_name}_{frame_index}_response.png')
        response_image = overlay_response_map(search_region_for_response, score_map)
        write_image(response_image, heatmap_image_path)

        heatmap_tir_image_path = os.path.join(output_path, f'{dataset_name}_{frame_index}_tir_response.png')
        response_tir_image = overlay_response_map(search_region_tir, score_map)
        write_image(response_tir_image, heatmap_tir_image_path)

    display_box = gt_box if gt_box is not None and bbox_is_valid(gt_box) else predicted_box

    if last_attention_map is not None:
        attention_image_path = os.path.join(output_path, f'{dataset_name}_{frame_index}_last_attention.png')
        attention_image = overlay_response_map(search_region_for_response, last_attention_map)
        write_image(attention_image, attention_image_path)

        attention_tir_image_path = os.path.join(output_path, f'{dataset_name}_{frame_index}_tir_last_attention.png')
        attention_tir_image = overlay_response_map(search_region_tir, last_attention_map)
        write_image(attention_tir_image, attention_tir_image_path)

        template_rgb_with_box = template_rgb.copy()
        template_tir_with_box = template_tir.copy()
        if template_gt_box is not None and bbox_is_valid(template_gt_box):
            draw_box_on_image_(template_rgb_with_box, template_gt_box, color=(0, 255, 0), thickness=2)
            draw_box_on_image_(template_tir_with_box, template_gt_box, color=(0, 255, 0), thickness=2)
        write_image(template_rgb_with_box, os.path.join(output_path, f'{dataset_name}_{frame_index}_template_rgb.png'))
        write_image(template_tir_with_box, os.path.join(output_path, f'{dataset_name}_{frame_index}_template_tir.png'))
        search_rgb = search_region_rgb.copy()
        search_tir = search_region_tir.copy()
        if display_box is not None:
            draw_box_on_image_(search_rgb, display_box, color=(255, 0, 0), thickness=2)
            draw_box_on_image_(search_tir, display_box, color=(255, 0, 0), thickness=2)
        write_image(search_rgb, os.path.join(output_path, f'{dataset_name}_{frame_index}_search_rgb.png'))
        write_image(search_tir, os.path.join(output_path, f'{dataset_name}_{frame_index}_search_tir.png'))

    # if predicted_mask is not None:
    #     output_image_path = os.path.join(output_path, f'{dataset_name}_{track_name}_{frame_index}_x_mask.png')
    #     write_image(predicted_mask, output_image_path)
    # if predicted_mask_on_full_search_image is not None:
    #     output_image_path = os.path.join(output_path, f'{dataset_name}_{track_name}_{frame_index}_x_mask_full.png')
    #     write_image(predicted_mask_on_full_search_image, output_image_path)


def denormalize_image(image_tensor, mean=[0.485, 0.456, 0.406, 0.449, 0.449, 0.449],
                      std=[0.229, 0.224, 0.225, 0.226, 0.226, 0.226]):
    mean_tensor = torch.tensor(mean, dtype=image_tensor.dtype, device=image_tensor.device)
    std_tensor = torch.tensor(std, dtype=image_tensor.dtype, device=image_tensor.device)
    image_tensor = image_tensor.permute(1, 2, 0)
    denormalized_image = image_tensor * std_tensor + mean_tensor

    return denormalized_image * 255


def make_display_tir(tir_image: np.ndarray):
    if tir_image.ndim == 2:
        tir_image = tir_image[:, :, None]
    if tir_image.shape[2] == 0:
        return np.zeros((*tir_image.shape[:2], 3), dtype=np.uint8)
    if tir_image.shape[2] == 1:
        tir_image = np.repeat(tir_image, 3, axis=2)
    return tir_image[:, :, :3].copy()


def should_visualize_frame(track_name: str, frame_index: int) -> bool:
    frame_filter = os.environ.get('MMLORAT_VIS_FRAMES', '').strip()
    if len(frame_filter) == 0:
        return True
    if frame_filter.lower() in ('none', 'false', 'off'):
        return False

    selected_frames = parse_visualization_frame_filter(frame_filter)
    frames = selected_frames.get(track_name)
    if frames is None:
        return False

    frame_index = int(frame_index)
    return frame_matches_filter(frame_index, frames)


def should_save_feature_frame(track_name: str, frame_index: int) -> bool:
    frame_filter = os.environ.get('MMLORAT_FEATURE_FRAMES', '').strip()
    if len(frame_filter) == 0:
        frame_filter = os.environ.get('MMLORAT_VIS_FRAMES', '').strip()
    if len(frame_filter) == 0:
        return True
    if frame_filter.lower() in ('none', 'false', 'off'):
        return False

    selected_frames = parse_visualization_frame_filter(frame_filter)
    frames = selected_frames.get(track_name)
    if frames is None:
        return False

    return frame_matches_filter(int(frame_index), frames)


def frame_matches_filter(frame_index: int, frames: set) -> bool:
    if 'all' in frames:
        return True
    return frame_index in frames or frame_index + 1 in frames


def parse_visualization_frame_filter(frame_filter: str):
    selected_frames = {}
    for item in frame_filter.split(','):
        item = item.strip()
        if len(item) == 0:
            continue
        if ':' in item:
            track_name, frames = item.split(':', 1)
        elif '=' in item:
            track_name, frames = item.split('=', 1)
        else:
            continue
        track_name = track_name.strip()
        if len(track_name) == 0:
            continue
        selected_frames.setdefault(track_name, set())
        for frame in frames.replace('|', '/').split('/'):
            frame = frame.strip()
            if len(frame) == 0:
                continue
            if frame.lower() == 'all':
                selected_frames[track_name].add('all')
            else:
                selected_frames[track_name].add(int(frame))
    return selected_frames


def save_feature_distribution_sample(dataset_name: str, track_name: str, frame_index: int,
                                     template_features: np.ndarray,
                                     search_features: np.ndarray,
                                     template_mask: np.ndarray,
                                     gt_bbox: Optional[np.ndarray],
                                     search_cropping_params: np.ndarray,
                                     search_region_size: np.ndarray):
    if not should_save_feature_frame(track_name, frame_index):
        return
    if gt_bbox is None:
        return

    search_mask = build_search_feature_mask(gt_bbox, search_cropping_params,
                                            search_region_size, search_features.shape[0])
    if search_mask is None or not np.any(search_mask):
        return

    output_path = get_current_task_context().get_current_epoch_output_path()
    if output_path is None:
        return
    output_path = os.path.join(output_path, 'feature_distribution', track_name)
    os.makedirs(output_path, exist_ok=True)
    output_file_path = os.path.join(output_path, f'{dataset_name}_{frame_index}.npz')

    np.savez_compressed(
        output_file_path,
        dataset_name=dataset_name,
        sequence_name=track_name,
        frame_index=np.asarray(frame_index, dtype=np.int64),
        template_features=np.asarray(template_features, dtype=np.float32),
        search_features=np.asarray(search_features, dtype=np.float32),
        template_mask=np.asarray(template_mask).reshape(-1).astype(np.bool_),
        search_mask=search_mask.reshape(-1).astype(np.bool_),
    )


def build_search_feature_mask(gt_bbox: np.ndarray, search_cropping_params: np.ndarray,
                              search_region_size: np.ndarray, token_count: int):
    gt_bbox = np.asarray(gt_bbox, dtype=np.float64)
    if not bbox_is_valid(gt_bbox):
        return None

    search_region_size = np.asarray(search_region_size, dtype=np.float64)
    cropped_bbox = apply_siamfc_cropping_to_boxes(gt_bbox, search_cropping_params)
    bbox_clip_to_image_boundary_(cropped_bbox, search_region_size)
    if not bbox_is_valid(cropped_bbox):
        return None

    feat_w = int(round(token_count ** 0.5))
    feat_h = token_count // feat_w
    if feat_w * feat_h != token_count:
        feat_w = token_count
        feat_h = 1

    scale = np.asarray([feat_w / search_region_size[0],
                        feat_h / search_region_size[1],
                        feat_w / search_region_size[0],
                        feat_h / search_region_size[1]], dtype=np.float64)
    feature_bbox = cropped_bbox * scale
    feature_bbox = bbox_rasterize(feature_bbox, dtype=np.int64)
    feature_bbox[0::2] = np.clip(feature_bbox[0::2], 0, feat_w)
    feature_bbox[1::2] = np.clip(feature_bbox[1::2], 0, feat_h)
    if feature_bbox[0] >= feature_bbox[2] or feature_bbox[1] >= feature_bbox[3]:
        center = ((cropped_bbox[:2] + cropped_bbox[2:]) * 0.5 *
                  np.asarray([feat_w / search_region_size[0], feat_h / search_region_size[1]]))
        center = np.clip(np.floor(center).astype(np.int64), [0, 0], [feat_w - 1, feat_h - 1])
        feature_bbox = np.asarray([center[0], center[1], center[0] + 1, center[1] + 1], dtype=np.int64)

    mask = np.zeros((feat_h, feat_w), dtype=np.bool_)
    mask[feature_bbox[1]:feature_bbox[3], feature_bbox[0]:feature_bbox[2]] = True
    return mask


def overlay_response_map(search_region: np.ndarray, score_map: np.ndarray, alpha: float = 0.45):
    score_map = np.asarray(score_map, dtype=np.float32)
    if score_map.ndim == 3:
        score_map = score_map.squeeze()
    score_map = score_map - np.nanmin(score_map)
    denom = np.nanmax(score_map)
    if denom > 1.e-6:
        score_map = score_map / denom
    score_map = cv2.resize(score_map, (search_region.shape[1], search_region.shape[0]),
                           interpolation=cv2.INTER_CUBIC)
    heatmap_bgr = cv2.applyColorMap(np.uint8(np.clip(score_map, 0., 1.) * 255), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(search_region, 1. - alpha, heatmap, alpha, 0.)
