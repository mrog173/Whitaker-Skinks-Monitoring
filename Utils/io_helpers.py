from pathlib import Path
import json
import csv
import yaml
import cv2
import re
import sys
import numpy as np

VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"}

def estimate_FPS(video_path, duration=False):
    """
    Returns the FPS of a video using OpenCV.
    If metadata is unreliable, it estimates FPS by sampling timestamps.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    #Try getting FPS from metadata first
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps and fps > 0:
        if not duration:
            cap.release()
            return fps
    else:
        #If that doesn't work estimate FPS by sampling timestamps
        timestamps = []
        count = 0
        while count < 50:
            ok, _ = cap.read()
            if not ok:
                break
            timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC))
            count += 1

        if len(timestamps) < 3:
            raise ValueError("Not enough frames to estimate FPS.")

        diffs = np.diff(timestamps)
        diffs = diffs[diffs > 0]
        fps = 1000.0 / np.median(diffs)
        if not duration:
            cap.release()
            return fps
        
    if nframes > 0:
        duration = nframes / fps
    else:
        # Try seek-to-end to get last timestamp
        cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1)
        cap.read()
        dur_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if dur_ms and dur_ms > 0:
            duration = dur_ms / 1000.0
    cap.release()
    if duration is None or duration <= 0 or np.isnan(duration):
        print("Could not determine duration from metadata or timestamps.")
        return None
    return duration
        

def natural_key(p):
    parts = re.split(r'(\d+)', p.name)
    return [int(x) if x.isdigit() else x.lower() for x in parts]

def read_first_frame(video_path):
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    frame = cv2.resize(frame, (1920,1080))
    cap.release()
    return frame if ok else None

def prepare_frame(frame_bgr, grayscale, mask=None):
    """
    Takes a frame in OpenCV BGR format, and applies pre-processing, 
    returning an image array (np.array).   
    """
    if grayscale:
        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame_bgr, (1920,1080))
    frame = cv2.GaussianBlur(frame, (5,5), 1.0, borderType=cv2.BORDER_REPLICATE)
    frame = frame.astype(np.float32) / 255.0

    if mask is not None:
        mh, mw = mask.shape[:2]
        fh, fw = frame.shape[:2]
        m = mask
        if (mh, mw) != (fh, fw):
            m = cv2.resize(mask, (fw, fh), interpolation=cv2.INTER_NEAREST)
        frame[m == 0] = 0

    if frame.ndim == 2:
        frame = frame[..., None]
    return frame

def list_videos(seq_dir):
    vids = [p for p in seq_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS]
    vids.sort(key=natural_key)
    return vids

def list_first_video_per_sequence(root):
    """
    For each immediate subfolder under root, pick the first video (natural sort).
    Returns [(rel_key, video_path), ...] where rel_key is the folder path
    relative to root (posix).
    """
    seqs = []
    for seq_dir in sorted([d for d in root.iterdir() if d.is_dir()], key=lambda p: p.name.lower()):
        vids = sorted([p for p in seq_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS], key=natural_key)
        if vids:
            seqs.append((seq_dir.relative_to(root).as_posix(), vids[0]))
        else:
            print(f"Warning: no videos found in {seq_dir}", file=sys.stderr)
    return seqs

def select_folder(initial_dir=None, title="Select a folder"):
    """
    Returns a folder path (pathlib.Path) to the chosen folder, 
    or None if the user cancels. Works with a GUI (tkinter) 
    when available; otherwise falls back to CLI input.
    """
    initial_dir = Path(initial_dir).expanduser() if initial_dir else Path.home()

    # Try GUI first
    try:
        import os
        # Check for Unix-like systems
        if os.name != "nt" and not os.environ.get("DISPLAY"):
            raise RuntimeError("No display")
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.update_idletasks()
        chosen = filedialog.askdirectory(initialdir=str(initial_dir), title=title)
        root.destroy()
        if not chosen:
            return None
        return Path(chosen)
    except Exception:
        try:
            entered = input(f"Enter a folder path (blank to cancel) [{initial_dir}]: ").strip()
        except EOFError:
            return None
        if not entered:
            return None
        p = Path(entered).expanduser()
        return p if p.exists() and p.is_dir() else None

def save_annotations(path, data):
    """
    Save the data produced by the annotator as a JSON file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)

def load_boxes(json_path):
    """
    Read the JSON file created by the annotator.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)
    
def load_config(path="config.yml"):
    """
    Load the config YAML file in the root directory.
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
def save_diffs(diffs, output_dir, events, filename, block_ghw):
    """
    Save the calculated differences to CSV files.
    """
    filename_csv = Path(filename.name+".csv")
    out_path = output_dir / filename_csv

    #Determine map length
    H, W = block_ghw[0], block_ghw[1]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "event"] + [f"map_({x},{y})" for y in range(H) for x in range(W)])

        for i, frame_idx in enumerate(sorted(diffs.keys())):
            d = diffs[frame_idx]
            e = events[i]
            mflat = np.asarray(d["map"]).ravel().tolist()
            w.writerow([int(frame_idx), e] + mflat)