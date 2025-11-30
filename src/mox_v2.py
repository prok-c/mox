import argparse
import os
import sys

import cv2
import numpy as np

WINDOW_NAME = "mox_v2"


def nothing(x):
    pass


def process_stream(source, init_delay=5, init_thresh=25, output_path=None):
    # Detect webcam vs file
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

    # Writer: 6 panels horizontally -> 6 * width
    writer = None
    if output_path is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w * 6, h))

    # Window + sliders
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1800, 900)
    cv2.waitKey(1)

    cv2.createTrackbar("Delay", WINDOW_NAME, int(init_delay), 60, nothing)
    cv2.createTrackbar("Threshold", WINDOW_NAME, int(init_thresh), 100, nothing)

    # Toggles
    boxes_enabled = True
    view_mode = 0  # 0 = multi, 1..6 = single panel

    buffer = []
    MIN_AREA = 150  # ignore tiny blobs

    print("mox_v2 running.")
    print("  ESC = quit")
    print("  b   = toggle bounding boxes")
    print("  0   = multi-view (all panels)")
    print("  1   = Original only")
    print("  2   = Heatmap only")
    print("  3   = Highlight only")
    print("  4   = Blur-on-motion only")
    print("  5   = Bright-on-motion only")
    print("  6   = Glow-on-motion only")

    while True:
        ret, frame = cap.read()

        # Loop files, exit webcam on end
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

        # --- MOTION / HEATMAP / MASK ---

        if len(buffer) <= delay_frames:
            # Not enough history yet: no motion
            heatmap_view = cv2.convertScaleAbs(frame, alpha=0.4, beta=0)
            motion_binary = np.zeros((h, w), dtype=np.uint8)

            # Highlight = nothing, Blur/Bright/Glow = original
            highlight_view = np.zeros_like(frame)
            blur_view = frame.copy()
            bright_view = frame.copy()
            glow_view = frame.copy()

        else:
            prev_frame = buffer[-delay_frames]
            if prev_frame.shape != frame.shape:
                prev_frame = cv2.resize(prev_frame, (w, h))

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

            diff = cv2.absdiff(gray, prev_gray)
            diff[diff < thresh_val] = 0

            # Binary mask for "moving parts"
            _, motion_binary = cv2.threshold(diff, thresh_val, 255, cv2.THRESH_BINARY)

            # Normalized diff for heatmap
            if np.max(diff) > 0:
                diff_norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
            else:
                diff_norm = diff
            diff_norm = diff_norm.astype(np.uint8)

            heat = cv2.applyColorMap(diff_norm, cv2.COLORMAP_JET)
            dark = cv2.convertScaleAbs(frame, alpha=0.4, beta=0)
            heatmap_view = cv2.addWeighted(dark, 1.0, heat, 0.8, 0)

            # --- HIGHLIGHT VIEW (only moving parts visible) ---
            highlight_view = cv2.bitwise_and(frame, frame, mask=motion_binary)

            # --- SOFT MASK (shared by blur / bright / glow) ---
            soft_mask = cv2.GaussianBlur(motion_binary, (31, 31), 0)
            mask_f = soft_mask.astype(np.float32) / 255.0
            mask_f_3 = cv2.merge([mask_f, mask_f, mask_f])

            frame_f = frame.astype(np.float32)

            # --- BLUR VIEW (only moving parts softly blurred, background sharp) ---
            blurred = cv2.GaussianBlur(frame, (21, 21), 0)
            blurred_f = blurred.astype(np.float32)

            blur_mix = frame_f * (1.0 - mask_f_3) + blurred_f * mask_f_3
            blur_view = blur_mix.astype(np.uint8)

            # --- BRIGHT VIEW (moving parts brighter on original) ---
            k_bright = 0.8  # brightness boost strength
            gain = 1.0 + k_bright * mask_f_3  # up to 1.8 in full motion zones
            bright_f = frame_f * gain
            bright_f = np.clip(bright_f, 0, 255)
            bright_view = bright_f.astype(np.uint8)

            # --- GLOW VIEW (aura around moving parts) ---
            glow_source = frame_f * mask_f_3
            glow_blur = cv2.GaussianBlur(glow_source, (61, 61), 0)
            strength = 1.2  # how strong the glow is
            glow_mix = frame_f + glow_blur * strength
            glow_mix = np.clip(glow_mix, 0, 255)
            glow_view = glow_mix.astype(np.uint8)

        # Copies for drawing boxes
        original_draw = frame.copy()
        heatmap_draw = heatmap_view.copy()

        moving_parts = 0

        # --- BOUNDING BOXES (optional) ---
        if boxes_enabled:
            contours, _ = cv2.findContours(
                motion_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_AREA:
                    continue

                moving_parts += 1
                x, y, w_box, h_box = cv2.boundingRect(cnt)

                # Green box on original
                cv2.rectangle(
                    original_draw,
                    (x, y),
                    (x + w_box, y + h_box),
                    (0, 255, 0),
                    2,
                )
                # Red box on heatmap
                cv2.rectangle(
                    heatmap_draw,
                    (x, y),
                    (x + w_box, y + h_box),
                    (0, 0, 255),
                    2,
                )

        # --- PANELS: 1..6 ---

        panel1 = original_draw
        panel2 = heatmap_draw
        panel3 = highlight_view
        panel4 = blur_view
        panel5 = bright_view
        panel6 = glow_view

        combined = np.hstack((panel1, panel2, panel3, panel4, panel5, panel6))

        # Count text in multi-view or single view when boxes ON
        if boxes_enabled and view_mode == 0:
            text = f"Moving parts: {moving_parts}"
            cv2.putText(
                combined,
                text,
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # --- CHOOSE WHAT TO DISPLAY BASED ON view_mode ---

        if view_mode == 0:
            # Multi-view; scale down to fit
            display = cv2.resize(combined, None, fx=0.45, fy=0.45)
        else:
            # Single-panel full-window view
            if view_mode == 1:
                single = panel1
            elif view_mode == 2:
                single = panel2
            elif view_mode == 3:
                single = panel3
            elif view_mode == 4:
                single = panel4
            elif view_mode == 5:
                single = panel5
            elif view_mode == 6:
                single = panel6
            else:
                single = panel1  # fallback

            single_disp = single.copy()

            if boxes_enabled:
                text = f"Moving parts: {moving_parts}"
                cv2.putText(
                    single_disp,
                    text,
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            display = cv2.resize(single_disp, None, fx=0.9, fy=0.9)

        # --- Writer always saves multi-view ---
        if writer is not None:
            writer.write(combined)

        cv2.imshow(WINDOW_NAME, display)

        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        if key == ord("b"):
            boxes_enabled = not boxes_enabled
            print(f"Bounding boxes {'ON' if boxes_enabled else 'OFF'}")
        if key == ord("0"):
            view_mode = 0
            print("View mode: multi (all panels)")
        if key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6")):
            selected = int(chr(key))
            if view_mode == selected:
                view_mode = 0
                print("View mode: multi (all panels)")
            else:
                view_mode = selected
                print(f"View mode: panel {selected} only")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "mox_v2 – multi-view motion: "
            "original, heatmap, highlight, blur, bright, glow "
            "with per-panel view shortcuts"
        )
    )

    parser.add_argument(
        "source",
        nargs="?",
        default="0",
        help="Video file path or webcam index (default: 0)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Save 6-panel output video",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=5,
        help="Initial frame delay for motion comparison",
    )
    parser.add_argument(
        "--thresh",
        type=int,
        default=25,
        help="Initial motion threshold (1–100)",
    )

    args = parser.parse_args()

    if not args.source.isdigit() and not os.path.exists(args.source):
        print(f"Warning: '{args.source}' may not exist. Trying anyway...")

    process_stream(
        source=args.source,
        init_delay=args.delay,
        init_thresh=args.thresh,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
