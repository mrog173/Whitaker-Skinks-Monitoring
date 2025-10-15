from pathlib import Path
import cv2
from pathlib import Path
import sys

from .io_helpers import save_annotations, list_first_video_per_sequence, read_first_frame

class Annotator:
    """
    A class to handle annotating the bounding box of the ROI.
    """
    def __init__(
            self,
            img_bgr,
            display_scale = 1.0,
            prebox = None,
        ):
        self.img = img_bgr
        self.h, self.w = img_bgr.shape[:2]
        self.scale = float(display_scale)

        self.pt1_disp = None
        self.pt2_disp = None
        self.box_image = None

        if self.scale != 1.0:
            self.disp = cv2.resize(self.img, (int(self.w * self.scale), int(self.h * self.scale)))
        else:
            self.disp = self.img.copy()

        if prebox is not None:
            x1, y1, x2, y2 = self.normalize_box(prebox)
            self.box_image = (x1, y1, x2, y2)

        self.window = "Annotator"

    def normalize_box(self, box):
        x1, y1, x2, y2 = box
        x1, x2 = sorted((int(x1), int(x2)))
        y1, y2 = sorted((int(y1), int(y2)))
        x1 = max(0, min(self.w - 1, x1))
        x2 = max(0, min(self.w - 1, x2))
        y1 = max(0, min(self.h - 1, y1))
        y2 = max(0, min(self.h - 1, y2))
        return x1, y1, x2, y2

    def disp_to_img_pt(self, pt_disp):
        if self.scale == 1.0:
            return pt_disp
        x = int(round(pt_disp[0] / self.scale))
        y = int(round(pt_disp[1] / self.scale))
        return (max(0, min(self.w - 1, x)), max(0, min(self.h - 1, y)))

    def draw_overlay(self, base):
        canvas = base.copy()
        lines = [
            f"s=save  r=reset  m=toggle  q/ESC=quit",
            "corners: click top-left then bottom-right",
        ]
        y0 = 24
        for i, text in enumerate(lines):
            cv2.putText(canvas, text, (8, y0 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, text, (8, y0 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        if self.pt1_disp is not None:
            if self.pt2_disp is not None:
                cv2.rectangle(canvas, self.pt1_disp, self.pt2_disp, (0, 165, 255), 2)
            else:
                cv2.drawMarker(canvas, self.pt1_disp, (0, 165, 255), cv2.MARKER_CROSS, 15, 2)

        if self.box_image is not None:
            x1, y1, x2, y2 = self.box_image
            p1 = (int(round(x1 * self.scale)), int(round(y1 * self.scale)))
            p2 = (int(round(x2 * self.scale)), int(round(y2 * self.scale)))
            overlay = canvas.copy()
            cv2.rectangle(overlay, p1, p2, (0, 255, 0), 2)
            cv2.addWeighted(overlay, 0.9, canvas, 0.1, 0, canvas)

        return canvas

    def on_mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.pt1_disp is None:
                self.pt1_disp = (x, y)
                self.pt2_disp = None
            else:
                self.pt2_disp = (x, y)
                self.finalize_box_from_points()
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.pt1_disp is not None and self.pt2_disp is None:
                self.pt2_disp = (x, y)

    def finalize_box_from_points(self):
        if self.pt1_disp is None or self.pt2_disp is None:
            return
        p1_img = self.disp_to_img_pt(self.pt1_disp)
        p2_img = self.disp_to_img_pt(self.pt2_disp)
        x1, y1 = p1_img
        x2, y2 = p2_img
        self.box_image = self.normalize_box((x1, y1, x2, y2))

    def run(self):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
        cv2.setMouseCallback(self.window, self.on_mouse)
        while True:
            cv2.imshow(self.window, self.draw_overlay(self.disp))
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")):
                cv2.destroyWindow(self.window)
                return None
            elif key == ord("r"):
                self.pt1_disp = None
                self.pt2_disp = None
                self.box_image = None
            elif key == ord("s"):
                if self.box_image is not None:
                    cv2.destroyWindow(self.window)
                    return self.box_image
                

def annotate_sequences(
    root,
    out,
    display_scale = 1.0,
    ):
    """
    Annotates the first frame of the first video in each sequence folder under `root`.
    Returns the annotation dict.

    Record schema per sequence key:
      {
        "video": "<video path>",
        "frame_idx": 0,
        "box": [x1, y1, x2, y2]
      }
    """
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")

    seqs = list_first_video_per_sequence(root)
    if not seqs:
        raise RuntimeError("No videos found under root.")
    
    annotations = {}

    for rel_key, video_path in seqs:
        img = read_first_frame(video_path)
        if img is None:
            print(f"Warning: failed to read first frame of {video_path}. Skipping.", file=sys.stderr)
            continue

        print(f"\nSequence: {rel_key}")
        print(f"Video (frame 0): {video_path}")

        annot = Annotator(img_bgr=img, display_scale=display_scale)
        box = annot.run()
        if box is None:
            print("Quit requested. Saving progress…")
            break

        x1, y1, x2, y2 = map(int, box)
        annotations[rel_key] = {
            "video": video_path.relative_to(root).as_posix(),
            "frame_idx": 0,
            "box": [x1, y1, x2, y2],
        }
        save_annotations(out/"boxes.json", annotations)
        cv2.imwrite(out/Path(rel_key+".jpg"), img)
        print(f"Saved: {rel_key} to {annotations[rel_key]['box']}")

    print(f"Total sequences annotated: {len(annotations)}")