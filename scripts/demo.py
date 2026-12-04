import argparse
import os
import os.path as osp
import numpy as np
import cv2
import torch
import gc
import sys
sys.path.append("./sam2")
from sam2.build_sam import build_sam2_video_predictor

color = [(255, 0, 0)]

# 각 줄이 x,y,w,h 형식인 텍스트 파일을 읽어 프레임별 박스 프롬프트를 만든다.
# 좌표를 정수로 변환한 뒤 (좌상단 x, 좌상단 y, 우하단 x, 우하단 y)로 저장한다.
# 반환값은 {프레임 번호: (박스 좌표, 객체 라벨 0)} 형태의 딕셔너리이다.
def load_txt(gt_path):
    with open(gt_path, 'r') as f:
        gt = f.readlines()
    prompts = {}
    for fid, line in enumerate(gt):
        x, y, w, h = map(float, line.split(','))
        x, y, w, h = int(x), int(y), int(w), int(h)
        prompts[fid] = ((x, y, x + w, y + h), 0)
    return prompts

# 체크포인트 경로에 포함된 모델 크기 이름으로 대응하는 SAMURAI 설정 파일을 선택한다.
# 지원하는 크기 이름이 없으면 ValueError를 발생시킨다.
def determine_model_cfg(model_path):
    if "large" in model_path:
        return "configs/samurai/sam2.1_hiera_l.yaml"
    elif "base_plus" in model_path:
        return "configs/samurai/sam2.1_hiera_b+.yaml"
    elif "small" in model_path:
        return "configs/samurai/sam2.1_hiera_s.yaml"
    elif "tiny" in model_path:
        return "configs/samurai/sam2.1_hiera_t.yaml"
    else:
        raise ValueError("Unknown model size in path!")

# 입력 경로가 .mp4로 끝나거나 실제 디렉터리이면 예측기에 전달할 경로를 그대로 반환한다.
# 디렉터리는 JPG 프레임 모음으로 사용하며, 두 조건에 해당하지 않으면 예외를 발생시킨다.
def prepare_frames_or_path(video_path):
    if video_path.endswith(".mp4") or osp.isdir(video_path):
        return video_path
    else:
        raise ValueError("Invalid video_path format. Should be .mp4 or a directory of jpg frames.")

# 명령행 인자(args)를 받아 모델 로드, 객체 추적, 결과 영상 저장 및 메모리 정리를 수행한다.
# 텍스트 파일의 첫 번째 박스를 첫 프레임에 적용해 객체 하나의 마스크를 전체 영상에서 추적한다.
def main(args):
    # 체크포인트에 맞는 설정과 GPU 예측기를 준비하고, 입력 경로 및 박스 정보를 읽는다.
    model_cfg = determine_model_cfg(args.model_path)
    predictor = build_sam2_video_predictor(
        model_cfg, args.model_path, device="cuda:0",
        hydra_overrides_extra=[f"++model.motion_model={args.motion_model}"])
    frames_or_path = prepare_frames_or_path(args.video_path)
    prompts = load_txt(args.txt_path)

    # 결과 영상에 마스크와 박스를 그릴 수 있도록 원본 프레임을 메모리에 읽어 둔다.
    # 이미지 폴더는 파일명 정렬 순서와 30 FPS를, MP4는 원본 프레임 순서와 FPS를 사용한다.
    frame_rate = 30
    if args.save_to_video:
        if osp.isdir(args.video_path):
            frames = sorted([osp.join(args.video_path, f) for f in os.listdir(args.video_path) if f.endswith((".jpg", ".jpeg", ".JPG", ".JPEG"))])
            loaded_frames = [cv2.imread(frame_path) for frame_path in frames]
            height, width = loaded_frames[0].shape[:2]
        else:
            cap = cv2.VideoCapture(args.video_path)
            frame_rate = cap.get(cv2.CAP_PROP_FPS)
            loaded_frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                loaded_frames.append(frame)
            cap.release()
            height, width = loaded_frames[0].shape[:2]

            if len(loaded_frames) == 0:
                raise ValueError("No frames were loaded from the video.")

    # 원본 프레임 크기와 결정된 FPS로 MP4 출력용 영상 작성기를 생성한다.
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.video_output_path, fourcc, frame_rate, (width, height))

    # 추론 모드와 FP16 자동 혼합 정밀도를 적용하고, 입력 영상 데이터는 CPU에 둔다.
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        state = predictor.init_state(frames_or_path, offload_video_to_cpu=True)
        # 첫 프레임의 박스를 객체 ID 0의 초기 프롬프트로 등록한다.
        bbox, track_label = prompts[0]
        _, _, masks = predictor.add_new_points_or_box(state, box=bbox, frame_idx=0, obj_id=0)

        # 초기 프롬프트를 바탕으로 프레임별 객체 ID와 예측 마스크를 차례로 얻는다.
        for frame_idx, object_ids, masks in predictor.propagate_in_video(state):
            mask_to_vis = {}
            bbox_to_vis = {}

            for obj_id, mask in zip(object_ids, masks):
                # 마스크 로짓이 0보다 큰 픽셀을 객체 영역으로 판단한다.
                mask = mask[0].cpu().numpy()
                mask = mask > 0.0
                # 객체 영역을 둘러싸는 (x, y, 너비, 높이) 박스를 계산한다.
                # 객체 영역이 없으면 좌표와 크기가 모두 0인 박스를 사용한다.
                non_zero_indices = np.argwhere(mask)
                if len(non_zero_indices) == 0:
                    bbox = [0, 0, 0, 0]
                else:
                    y_min, x_min = non_zero_indices.min(axis=0).tolist()
                    y_max, x_max = non_zero_indices.max(axis=0).tolist()
                    bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
                bbox_to_vis[obj_id] = bbox
                mask_to_vis[obj_id] = mask

            if args.save_to_video:
                # 원본 프레임 위에 마스크 색상을 0.2 가중치로 합성하고 박스 테두리를 그린다.
                img = loaded_frames[frame_idx]
                for obj_id, mask in mask_to_vis.items():
                    mask_img = np.zeros((height, width, 3), np.uint8)
                    mask_img[mask] = color[(obj_id + 1) % len(color)]
                    img = cv2.addWeighted(img, 1, mask_img, 0.2, 0)

                for obj_id, bbox in bbox_to_vis.items():
                    cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[0] + bbox[2], bbox[1] + bbox[3]), color[obj_id % len(color)], 2)

                out.write(img)

        # 영상 저장을 마치면 출력 파일의 작성기를 해제한다.
        if args.save_to_video:
            out.release()

    # 예측기와 추적 상태를 삭제하고, 가비지 컬렉션 및 PyTorch의 GPU 캐시 정리를 수행한다.
    del predictor, state
    gc.collect()
    torch.clear_autocast_cache()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", required=True, help="Input video path or directory of frames.")
    parser.add_argument("--txt_path", required=True, help="Path to ground truth text file.")
    parser.add_argument("--model_path", default="sam2/checkpoints/sam2.1_hiera_base_plus.pt", help="Path to the model checkpoint.")
    parser.add_argument("--video_output_path", default="demo.mp4", help="Path to save the output video.")
    parser.add_argument("--save_to_video", default=True, help="Save results to a video.")
    parser.add_argument("--motion_model", default="cv", choices=["cv", "ca", "adaptive_cv", "adaptive_ca"],
                        help="SAMURAI motion model (cv = original Kalman filter).")
    args = parser.parse_args()
    main(args)
