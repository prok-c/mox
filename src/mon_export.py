import argparse
import os
import sys

import cv2
import numpy as np


def process_video(
    source,
    output_path,
    mode="bright",
    delay=5,
    thresh=25,
    boxes=False,
):
    """
    mode: 'original', 'heatmap', 'highlight', 'blur', 'bright', 'glow'
    boxes: True/False -> draw motion bounding boxes
    """

    is_camera = source.isdigit()

    if is_camera:
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open source: {source}")
        sys.exit(1)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 25.0  # fallback

    # Writer: single view, same resolution
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    buffer = []
    MIN_AREA = 150  # ignore tiny blobs

    print(f"Exporting '{mode}' view from {source} -> {output_path}")
    print(f"Resolution: {w}x{h}, FPS: {fps:.2f}, Boxes: {boxes}")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_idx += 1
        buffer.append(frame.copy())

        if len(buffer) <= delay:
            # Not enough history yet
            out_frame = frame.copy()
            writer.write(out_frame)
            continue

        prev_frame = buffer[-delay]
        if prev_frame.shape != frame.shape:
            prev_frame = cv2.resize(prev_frame, (w, h))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

        diff = cv2.absdiff(gray, prev_gray)
        diff[diff < thresh] = 0

        # Binary mask for moving parts
        _, motion_binary = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)

        # Normalized diff for heatmap mode
        if np.max(diff) > 0:
            diff_norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
        else:
            diff_norm = diff
        diff_norm = diff_norm.astype(np.uint8)

        # Soft mask for blur / bright / glow
        soft_mask = cv2.GaussianBlur(motion_binary, (31, 31), 0)
        mask_f = soft_mask.astype(np.float32) / 255.0
        mask_f_3 = cv2.merge([mask_f, mask_f, mask_f])

        frame_f = frame.astype(np.float32)

        # Base views per mode
        if mode == "original":
            out = frame.copy()

        elif mode == "heatmap":
            heat = cv2.applyColorMap(diff_norm, cv2.COLORMAP_JET)
            dark = cv2.convertScaleAbs(frame, alpha=0.4, beta=0)
            out = cv2.addWeighted(dark, 1.0, heat, 0.8, 0)

        elif mode == "highlight":
            # Only moving pixels, background black
            out = cv2.bitwise_and(frame, frame, mask=motion_binary)

        elif mode == "blur":
            # Only moving parts softly blurred on original
            blurred = cv2.GaussianBlur(frame, (21, 21), 0)
            blurred_f = blurred.astype(np.float32)
            blur_mix = frame_f * (1.0 - mask_f_3) + blurred_f * mask_f_3
            out = blur_mix.astype(np.uint8)

        elif mode == "bright":
            # Moving parts brighter on original
            k = 0.8  # brightness boost
            gain = 1.0 + k * mask_f_3
            bright_f = frame_f * gain
            bright_f = np.clip(bright_f, 0, 255)
            out = bright_f.astype(np.uint8)

        elif mode == "glow":
            # Glow/bloom around moving parts
            # 1. Base soft mask from motion
            # 2. Multiply by frame -> glow source
            # 3. Heavy blur -> halo
            # 4. Add to original
            glow_source = frame_f * mask_f_3
            glow_blur = cv2.GaussianBlur(glow_source, (61, 61), 0)
            strength = 1.2  # how strong the glow is
            glow_mix = frame_f + glow_blur * strength
            glow_mix = np.clip(glow_mix, 0, 255)
            out = glow_mix.astype(np.uint8)

        else:
            print(f"Unknown mode '{mode}', defaulting to original.")
            out = frame.copy()

        # Optional bounding boxes
        if boxes:
            contours, _ = cv2.findContours(
                motion_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_AREA:
                    continue

                x, y, w_box, h_box = cv2.boundingRect(cnt)
                cv2.rectangle(
                    out,
                    (x, y),
                    (x + w_box, y + h_box),
                    (0, 255, 0),
                    2,
                )

        writer.write(out)

        if frame_idx % 50 == 0:
            print(f"Processed {frame_idx} frames...", end="\r")

    print(f"\nDone. Total frames: {frame_idx}")

    cap.release()
    writer.release()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "mox_export – export motion-based video in a single chosen view "
            "(original/heatmap/highlight/blur/bright/glow) at original resolution and fps."
        )
    )

    parser.add_argument(
        "source",
        help="Input video file path (camera index also works, but mostly meant for files)",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output video file path (e.g. out.mp4)",
    )
    parser.add_argument(
        "--mode",
        choices=["original", "heatmap", "highlight", "blur", "bright", "glow"],
        default="bright",
        help="Which visual mode to export (default: bright)",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=5,
        help="Frame delay between current and comparison frame (default: 5)",
    )
    parser.add_argument(
        "--thresh",
        type=int,
        default=25,
        help="Motion threshold 1–255 (default: 25)",
    )
    parser.add_argument(
        "--boxes",
        action="store_true",
        help="If set, draw bounding boxes on moving parts",
    )

    args = parser.parse_args()

    if not args.source.isdigit() and not os.path.exists(args.source):
        print(f"Error: '{args.source}' does not exist.")
        sys.exit(1)

    process_video(
        source=args.source,
        output_path=args.output,
        mode=args.mode,
        delay=args.delay,
        thresh=args.thresh,
        boxes=args.boxes,
    )


if __name__ == "__main__":
    main()
