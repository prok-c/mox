import argparse
import os
import sys

import cv2
import numpy as np

WINDOW_NAME = "mox"  # simple window name


def nothing(x):
    pass


def process_stream(source, init_delay=5, init_thresh=25, output_path=None):
    # Detect if webcam
    is_camera = source.isdigit()

    # Open capture
    if is_camera:
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open source: {source}")
        sys.exit(1)

    # Writer
    writer = None
    if output_path is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w * 2, h))  # double width

    # Window setup
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1600, 720)
    cv2.waitKey(1)

    # Trackbars
    cv2.createTrackbar("Delay", WINDOW_NAME, int(init_delay), 60, nothing)
    cv2.createTrackbar("Threshold", WINDOW_NAME, int(init_thresh), 100, nothing)

    buffer = []

    print("Press ESC to quit.")

    while True:
        ret, frame = cap.read()

        # File ended → loop
        if not ret or frame is None:
            if not is_camera:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                buffer.clear()
                continue
            else:
                break

        buffer.append(frame.copy())

        delay_frames = max(1, cv2.getTrackbarPos("Delay", WINDOW_NAME))
        thresh_val = max(1, cv2.getTrackbarPos("Threshold", WINDOW_NAME))

        h, w = frame.shape[:2]

        # --- Motion Heatmap Calculation ---
        if len(buffer) <= delay_frames:
            # Not enough history
            heatmap_view = cv2.convertScaleAbs(frame, alpha=0.4, beta=0)
        else:
            prev_frame = buffer[-delay_frames]

            # Fix size mismatch
            if prev_frame.shape != frame.shape:
                prev_frame = cv2.resize(prev_frame, (w, h))

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

            diff = cv2.absdiff(gray, prev_gray)

            diff[diff < thresh_val] = 0

            if np.max(diff) > 0:
                diff_norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
            else:
                diff_norm = diff

            diff_norm = diff_norm.astype(np.uint8)

            heat = cv2.applyColorMap(diff_norm, cv2.COLORMAP_JET)

            dark = cv2.convertScaleAbs(frame, alpha=0.4, beta=0)

            heatmap_view = cv2.addWeighted(dark, 1.0, heat, 0.8, 0)

        # --- Combine original + heatmap side by side ---
        combined = np.hstack((frame, heatmap_view))

        # Upscale for viewing
        display = cv2.resize(combined, None, fx=1.2, fy=1.2)

        # Optional output write (original size, side by side)
        if writer is not None:
            writer.write(combined)

        cv2.imshow(WINDOW_NAME, display)

        # Close on X
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

        # ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="mox – motion heatmap side-by-side")

    parser.add_argument(
        "source",
        nargs="?",
        default="0",
        help="Video file or camera index (default webcam 0)",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Save side-by-side output video",
        default=None,
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=5,
        help="Initial delay (frames) for motion computation",
    )
    parser.add_argument(
        "--thresh",
        type=int,
        default=25,
        help="Initial threshold for motion sensitivity",
    )

    args = parser.parse_args()

    if not args.source.isdigit() and not os.path.exists(args.source):
        print(f"Warning: '{args.source}' may not exist, trying anyway...")

    process_stream(
        source=args.source,
        init_delay=args.delay,
        init_thresh=args.thresh,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
