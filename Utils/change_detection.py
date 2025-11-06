import numpy as np
from pathlib import Path
from .io_helpers import load_boxes, prepare_frame, save_diffs, list_videos, estimate_FPS
from .debugging import *
import cv2
import sys
import re
from datetime import datetime, timedelta
from collections import defaultdict
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import FuncFormatter
from tqdm.auto import tqdm

#Regex to extract times from video titles
SWANN_RE   = re.compile(r".*-(\d{8})-(\d{6})-(\d{6})-")
CONCORD_RE = re.compile(r".*?(\d{8})_(\d{6})-(\d{6})$")
REOLINK_RE = re.compile(r"^\d{2}_(\d{8})(\d{6})$")
VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"}

def normalize_box(box, w, h):
    x1, y1, x2, y2 = map(int, box)
    x1, x2 = sorted((max(0, x1), min(w - 1, x2)))
    y1, y2 = sorted((max(0, y1), min(h - 1, y2)))
    return x1, y1, x2, y2

def box_to_mask(box, shape, fill_value = 255):
    """
    Produce a mask of size shape using the provided bounding box.
    """
    h, w = shape[:2]
    x1, y1, x2, y2 = normalize_box(box, w, h)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2+1, x1:x2+1] = fill_value
    return mask

def diff_metric(a, b, metric, block_hw):
    """
    Take two images (a and b), divide it into blocks based on the block height width provided. 
    Outputs a dictionary with a grid of scores, based on the metrics. 

    a, b: float in [0,1], with a shape (H,W) or (H,W,C)
    metric: 'mad' | 'mse' | 'ssim'
    block_hw: (bh, bw).
    """
    if a.shape != b.shape:
        raise ValueError(f"Shapes differ: {a.shape} vs {b.shape}")

    a = a.astype(np.float32, copy=False)
    b = b.astype(np.float32, copy=False)
    if a.ndim == 2:
        a = a[..., None]
        b = b[..., None]

    H, W, C = a.shape

    #Block path (non-overlapping)
    bh, bw = block_hw
    H_eff = (H // bh) * bh
    W_eff = (W // bw) * bw
    if H_eff == 0 or W_eff == 0:
        raise ValueError(f"Block size {block_hw} too large for image {H}x{W}")

    #Crop to only take the part of the frames we can fit blocks
    a = a[:H_eff, :W_eff, :]
    b = b[:H_eff, :W_eff, :]
    ny, nx = H_eff // bh, W_eff // bw

    #Simple metrics
    if metric in ("mad", "mse"):
        d = np.abs(a - b) if metric == "mad" else (a - b) ** 2
        d = d.mean(axis=2)
        score_map = d.reshape(ny, bh, nx, bw).mean(axis=(1, 3)).astype(np.float32)
        return {"map": score_map}

    #Vectorized SSIM
    aB = a.reshape(ny, bh, nx, bw, C)
    bB = b.reshape(ny, bh, nx, bw, C)

    ex  = aB.mean(axis=(1,3))
    ey  = bB.mean(axis=(1,3))
    ex2 = (aB*aB).mean(axis=(1,3))
    ey2 = (bB*bB).mean(axis=(1,3))
    exy = (aB*bB).mean(axis=(1,3))

    varx = ex2 - ex*ex
    vary = ey2 - ey*ey
    cov  = exy - ex*ey

    C1 = 0.01**2; C2 = 0.03**2
    num = (2*ex*ey + C1) * (2*cov + C2)
    den = ((ex*ex + ey*ey + C1) * (varx + vary + C2) + 1e-12)
    ssim = num / den
    score_map = (1.0 - ssim.mean(axis=-1)).astype(np.float32)

    return {"map": score_map}

def process_sequence(
        seq_dir,
        output_folder,
        metric,
        grayscale,
        block_hw = None,
        stride = 5
    ):
    """
    Processes one sequence (folder: seq_dir) of videos, applying the metric between adjacent frames
    at a stride of n seconds. All outputs are saved in the provided directory.
    """

    #Load the bounding box for this sequence
    boxes = load_boxes(output_folder/Path("boxes.json"))
    if seq_dir.name not in boxes or "box" not in boxes[seq_dir.name]:
        raise KeyError(f"No box found for sequence '{seq_dir.name}' in boxes.json")
    box = boxes[seq_dir.name]["box"]

    #List videos for this sequence
    vids = list_videos(seq_dir)
    if not vids:
        raise RuntimeError(f"No videos found in: {seq_dir}")

    #Precompute the number of comparisons for progress bar if frame counts are reliable
    total_diffs = 0
    unknown_total = False
    for vp in vids:
        #Estimate FPS by frame count and duration 
        fps = estimate_FPS(str(vp))

        cap = cv2.VideoCapture(str(vp))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n <= 0:
            unknown_total = True
            break

        sample_count = int((n + (stride*fps) - 1) // (stride*fps))
        total_diffs += max(sample_count - 1, 0)

    total = None if unknown_total else total_diffs
    pbar = tqdm(total=total, desc=f"{seq_dir.name}", unit="diff") if tqdm else None

    #Loop through videos 
    diffs = defaultdict(dict)
    mask_arr, prev_sample, sample_idx = None, None, 0
    for vp in vids:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            print(f"Warning: failed to open {vp}", file=sys.stderr)
            continue

        #Reduce internal buffer if backend supports it
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        except Exception:
            pass

        #Decode first frame to get size and prep mask once
        ok = cap.grab()
        if not ok:
            cap.release(); continue
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            cap.release(); continue

        if mask_arr is None:
            mask_arr = box_to_mask(box, (1080, 1920), 1).astype(np.float32, copy=False)

        #Prepare first sample
        prev_sample = prepare_frame(frame, grayscale=grayscale, mask=mask_arr)

        fidx = 0
        step = max(1, int(round(stride*fps,0)))
        sample_idx += 1
        fidx += 1

        #Main loop
        while True:
            for _ in range(step - 1):
                if not cap.grab():
                    ok = False
                    break
            else:
                ok = cap.grab()
            if not ok:
                break

            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break

            #Prepare and calculate the differences
            cur = prepare_frame(frame, grayscale=grayscale, mask=mask_arr)
            if prev_sample is not None:
                idx = sample_idx - 1
                diffs[idx] = diff_metric(prev_sample, cur, metric, block_hw)
                pbar.update(1)

            prev_sample = cur
            sample_idx += 1
            fidx += step

        pbar.update(1)
        cap.release()

    pbar.close()
    return diffs

def classify_events_from_diffs(
        diffs,
        metric,
        expand_indices = 2,
        block_hw = (9, 16)
    ):
    """
    Classifies the calculated score maps into differences using the analyse_events function.
    """
    #Sort keys to get a consistent temporal order
    ks = sorted(diffs.keys())

    if block_hw is None:
        first_map = diffs[ks[0]]["map"]
        block_hw = tuple(first_map.shape[:2])

    H, W = block_hw

    #Stack maps with an initial zero grid
    maps = [np.zeros((H, W), dtype=np.float32)]
    maps += [np.asarray(diffs[i]["map"], dtype=np.float32).reshape(H, W) for i in ks]
    ygrid = np.stack(maps, axis=0) #(N,H,W)
    yvals = ygrid.reshape(ygrid.shape[0], -1) #(N,H*W)
    events = analyse_events(yvals, metric, expand1=expand_indices)
    return ygrid, events
    
def dilate_mask(mask: np.ndarray, radius: int):
    """
    Dilates the 1D mask of events.
    """
    if radius <= 0 or mask.size == 0:
        return mask
    idx = np.where(mask)[0]
    out = np.zeros_like(mask, dtype=bool)
    N = mask.size
    for i in idx:
        a, b = max(0, i - radius), min(N, i + radius + 1)
        out[a:b] = True
    return out

def rolling_or(mask, k):
    """
    Temporal OR with a (2k+1) box window.
    """
    if k <= 0:
        return mask
    out = mask.copy()
    for r in range(1, k+1):
        out[:-r] |= mask[r:]
        out[r:]  |= mask[:-r]
    return out

def analyse_events(
        yvals,
        metric,
        min_cells = 1,             #at least this many active cells for a frame to be Event 2
        max_cells = 14,            #at most this many (keeps movement sparse)
        use_nonzero_den = False,   #proportion denominator: all cells vs only nonzero cells
        expand1 = 1,               #expand lighting forward by this many frames
        suppress2_around1 = 1,     #suppress Event 2 within +/- this many frames around lighting
        smooth_k = 0,              #temporal OR half-width (1 ≈ +/-1 frame)
        sampling_seconds = 5       #5→radius0, 10→1, 20→2, 30→3
    ):
    """
    This applies the thresholds/logic defined
    """
    #Hardcoded thresholds used in the paper
    #There appears to be some differences in implementation between the experimental
    #and this packaged version, so some have been changed slightly to replicate results.
    if metric == "ssim":
        light_abs_thr = 0.02        #Median absolute threshold
        light_prop_thr = 0.25       #Greater than or equal to this fraction of cells above light_abs_thr means it is likely lighting
        move_abs_thr = 0.02         #Absolute floor for a cell to be “active”
        move_z_thr = 3.5            #Robust z-score threshold for a cell
    elif metric == "mad":
        light_abs_thr = 0.08        #Median absolute threshold
        light_prop_thr = 0.25       #Greater than or equal to this fraction of cells above light_abs_thr means it is likely lighting
        move_abs_thr = 0.008        #Absolute floor for a cell to be “active”
        move_z_thr = 3.5            #Robust z-score threshold for a cell
    elif metric == "mse":
        light_abs_thr = 0.01        #Median absolute threshold
        light_prop_thr = 0.25       #Greater than or equal to this fraction of cells above light_abs_thr means it is likely lighting
        move_abs_thr = 0.0005       #Absolute floor for a cell to be “active”
        move_z_thr = 3.5            #Robust z-score threshold for a cell

    N, HW = yvals.shape
    y = yvals.astype(np.float32, copy=True)

    #Robust z-score
    med = np.median(y, axis=1)
    mad = np.median(np.abs(y - med[:, None]), axis=1)
    eps = 1e-8
    rzs = (y - med[:, None]) / (mad[:, None] + eps)

    #Lighting is defined as any cells above a modest absolute threshold
    above_light = (y >= light_abs_thr)
    den_all = float(HW)
    if use_nonzero_den:
        den = np.count_nonzero(y, axis=1).astype(float)
        den = np.where(den == 0, den_all, den)
    else:
        den = den_all

    prop_light = above_light.sum(axis=1) / den
    is1 = prop_light >= light_prop_thr

    #Movement requires both absolute and robust z thresholds
    move_cells = (y >= move_abs_thr) & (rzs >= move_z_thr)
    k = move_cells.sum(axis=1)

    #Smooth cell activity over time before counting
    if smooth_k > 0:
        move_cells_sm = np.zeros_like(move_cells, dtype=bool)
        for j in range(HW):
            move_cells_sm[:, j] = rolling_or(move_cells[:, j], smooth_k)
        k = move_cells_sm.sum(axis=1)
    else:
        move_cells_sm = move_cells

    is2 = (k >= int(min_cells)) & (k <= int(max_cells))

    #Expand lighting events and suppress movement nearby
    is1_exp = is1.copy()
    if expand1 > 0:
        for s in range(1, expand1 + 1):
            is1_exp[s:] |= is1[:-s]

    if suppress2_around1 > 0 and is1_exp.any():
        sup = dilate_mask(is1_exp, suppress2_around1)
        is2 &= ~sup

    #Widen detections for coarse sampling
    widen = max(0, (sampling_seconds // 10))
    if widen > 0 and is2.any():
        is2 = dilate_mask(is2, widen)

    #Lighting overrides movement
    events = np.zeros(N, dtype=np.int8)
    events[is2] = 2
    events[is1_exp] = 1
    return events

def save_movement_heatmap(
        seq_dir,
        output_folder,
        events,
        ygrid,
        cell_thr,
        overlay_alpha = 0.55,
        cmap = "inferno"
    ):
    """
    Build a per-cell count heatmap and save an overlay jpg.
    """
    events = np.asarray(events).ravel()
    ygrid = np.asarray(ygrid)
    if ygrid.ndim != 3:
        raise ValueError(f"ygrid must be (N,H,W), got {ygrid.shape}")
    N_y, H, W = ygrid.shape
    N_e = events.shape[0]

    #Align lengths conservatively (take the min).
    N = min(N_y, N_e)
    if N == 0:
        raise ValueError("No overlapping frames between events and ygrid.")
    if (N_y != N_e):
        print(f"Warning: length mismatch (ygrid={N_y}, events={N_e}). Using first {N} frames.")
    ygrid = ygrid[:N]
    events = events[:N].astype(int, copy=False)
    frame_mask = (events == 2)

    #Provides some warnings if there are issues for debugging.
    sel_cnt = int(frame_mask.sum())
    if sel_cnt == 0:
        print("Warning: selected 0 frames; counts will be all zeros.")
        counts = np.zeros((H, W), dtype=np.int32)
    else:
        selected = np.nan_to_num(ygrid[frame_mask], nan=0.0, posinf=0.0, neginf=0.0)
        counts = (selected >= float(cell_thr)).sum(axis=0).astype(np.int32)

        #If still zero, provide some diagnostics
        if counts.max() == 0:
            vmin = float(selected.min())
            vmax = float(selected.max())
            print(f"Warning: Heatmap counts are zero. selected.min={vmin:.4g}, selected.max={vmax:.4g}, thr={cell_thr}")

    #Read base frame for overlay
    base_jpg = (Path(output_folder) / f"{seq_dir.name}.jpg")
    if not base_jpg.exists():
        raise FileNotFoundError(f"Base frame not found: {base_jpg} (expected a JPG to overlay onto)")
    base_frame_bgr = cv2.imread(str(base_jpg), cv2.IMREAD_COLOR)
    if base_frame_bgr is None:
        raise RuntimeError(f"Failed to load image: {base_jpg}")
    base_frame_rgb = cv2.cvtColor(base_frame_bgr, cv2.COLOR_BGR2RGB)
    fh, fw = base_frame_rgb.shape[:2]

    #Resize heatmap counts to fit image loaded
    counts_big = cv2.resize(counts, (fw, fh), interpolation=cv2.INTER_NEAREST)

    #Format plot and add colourbar
    fig, ax = plt.subplots(figsize=(fw/100, fh/100), dpi=100)
    ax.imshow(base_frame_rgb)
    vmax = max(int(counts.max()), 1)
    im = ax.imshow(counts_big, alpha=overlay_alpha, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_axis_off()

    #Put colourbar on new axis, same height as ax
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2%", pad=0.05)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Count ≥ threshold per cell", rotation=90, fontsize=20)
    cbar.ax.tick_params(labelsize=14)

    #Save figure
    out_dir = Path(output_folder); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{seq_dir.name}_heatmap.jpg"
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.0, dpi=100)
    plt.close(fig)

    return out_path, counts

def find_seq_times(seq_dir: Path):
    """
    Use first and last video names in seq_dir to determine overall (start, end).
    Parse start/end datetimes from filename: "...-YYYYMMDD-HHMMSS-HHMMSS-..."
    Uses (None, None) if parsing fails.
    """
    vids = sorted([p for p in seq_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS])
    if not vids:
        return None, None

    def parse_time(p):
        s = p.stem
        m = SWANN_RE.match(s)
        if m:
            ymd,a,b = m.groups()
            d = datetime.strptime(ymd,"%Y%m%d").date()
            st = datetime.combine(d, datetime.strptime(a,"%H%M%S").time())
            et = datetime.combine(d, datetime.strptime(b,"%H%M%S").time())
            return st, (et if et>=st else et+timedelta(days=1))
        m = CONCORD_RE.match(s)
        if m:
            ymd,a,b = m.groups()
            d = datetime.strptime(ymd,"%Y%m%d").date()
            st = datetime.combine(d, datetime.strptime(a,"%H%M%S").time())
            et = datetime.combine(d, datetime.strptime(b,"%H%M%S").time())
            return st, (et if et>=st else et+timedelta(days=1))
        m = REOLINK_RE.match(s)
        if m:
            ymd,a = m.groups()
            d = datetime.strptime(ymd,"%Y%m%d").date()
            st = datetime.combine(d, datetime.strptime(a,"%H%M%S").time())
            return st, None
        return None, None
    
    s0, _ = parse_time(vids[0])
    if s0 is None: return (None, None)

    s1, e1 = parse_time(vids[-1])
    if e1 is None:
        if s1 is None: return (None, None)
        d = estimate_FPS(vids[-1], True)
        if d is None: return (None, None)
        e1 = s1 + timedelta(seconds=d)

    if e1 < s0: e1 += timedelta(days=1)
    return s0, e1

def save_plot(seq_dir, output_folder, events, ygrid, top_limit):
    """
    Saves the plot of cell values (metric, e.g., SSIM) over frames/time, with highlighting for 
    the detected events.
    """
    events = np.asarray(events).ravel()
    ygrid = np.asarray(ygrid)
    if ygrid.ndim != 3:
        raise ValueError("ygrid must have shape (N,H,W)")
    N = ygrid.shape[0]
    if len(events) != N:
        raise ValueError(f"events length {len(events)} must match ygrid length {N}")

    x = np.arange(N)
    yvals = ygrid.reshape(N, -1)
    fig, ax = plt.subplots(figsize=(12, 6))

    #Background shading dependent on the event detected
    for i, e in enumerate(events):
        if e == 2:
            ax.axvspan(i-0.5, i+0.5, color="blue", alpha=0.1)
        elif e == 1:
            ax.axvspan(i-0.5, i+0.5, color="green", alpha=0.1)

    #Scatter plot for all all cells across time
    for c in range(yvals.shape[1]):
        ax.scatter(x, yvals[:, c], s=4, alpha=0.4, color="black")

    #Formatting for figure
    ax.set_ylim(0, 1.1)
    ax.set_xlim(0, max(N-1, 0))
    ax.set_xlabel("Time (frames)")
    ax.set_ylabel("Cell value")
    ax.set_title(f"All grid cell values over time: {seq_dir.name}")

    #Place the real timestamp above the sequence
    start_dt, end_dt = find_seq_times(seq_dir)
    if start_dt is not None and end_dt is not None and N > 1 and end_dt > start_dt:
        total_sec = (end_dt - start_dt).total_seconds()
        def idx_to_sec(idx):
            return (idx / (N - 1)) * total_sec

        def sec_to_idx(sec):
            return (sec / total_sec) * (N - 1)

        sec_ax = ax.secondary_xaxis('top', functions=(idx_to_sec, sec_to_idx))

        def _fmt_hms(sec, pos=None):
            t = start_dt + timedelta(seconds=sec)
            return t.strftime("%H:%M:%S")

        sec_ax.set_xlabel("Timestamp (HH:MM:SS)")
        sec_ax.xaxis.set_major_formatter(FuncFormatter(_fmt_hms))
    else:
        sec_ax = ax.secondary_xaxis('top')
        sec_ax.set_xlabel("Timestamp (unavailable)")

    #Output the figure
    out_dir = Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{seq_dir.name}_all_cells_timeseries.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path

def save_bbox_grid_overlay(seq_dir, output_folder, grid_shape):
    """
    For better interpretability/validation, output an image with a grid and
    the ROI bounding box.
    """
    base_name = f"{seq_dir.name}.jpg"
    out_dir = Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_name = seq_dir.name
    base_path = out_dir / (base_name if base_name else f"{seq_name}.jpg")
    if not base_path.exists():
        raise FileNotFoundError(f"Base image not found: {base_path}")

    #Load base image (BGR)
    img = cv2.imread(str(base_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to load image: {base_path}")
    h, w = img.shape[:2]

    #Load bounding box
    boxes = load_boxes(out_dir / "boxes.json")
    box_raw = boxes[seq_name]["box"]

    #Normalize box to (x1, y1, x2, y2), ints, clipped to image
    if isinstance(box_raw, dict):
        x1, y1, x2, y2 = box_raw["x1"], box_raw["y1"], box_raw["x2"], box_raw["y2"]
    else:
        x1, y1, x2, y2 = box_raw
    x1, y1, x2, y2 = map(int, [round(x1), round(y1), round(x2), round(y2)])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    #Prepare an overlay for the grid (for alpha blending)
    overlay = img.copy()

    Gh, Gw = map(int, grid_shape)
    #Draw vertical grid lines
    for c in range(1, Gw):
        x = int(round(c * (w / Gw)))
        cv2.line(overlay, (x, 0), (x, h), (0,255,255), 1, lineType=cv2.LINE_AA)
    #Draw horizontal grid lines
    for r in range(1, Gh):
        y = int(round(r * (h / Gh)))
        cv2.line(overlay, (0, y), (w, y), (0,255,255), 1, lineType=cv2.LINE_AA)

    #Blend grid onto image
    img = cv2.addWeighted(overlay, 0.35, img, 1.0 - 0.35, 0.0)

    #Draw bounding box last (opaque)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0,0,255), thickness=3, lineType=cv2.LINE_AA)

    out_path = out_dir / f"{seq_name}_bbox_grid.jpg"
    if not cv2.imwrite(str(out_path), img):
        raise RuntimeError(f"Failed to write output: {out_path}")
    return out_path


def process_all_sequences(input_folder, output_folder, cfg):
    """
    Loops through sequences in the selected directory, processes them, classifies events, and produces outputs.
    """
    seq_dirs = [d for d in sorted(input_folder.iterdir(), key=lambda p: p.name.lower()) if d.is_dir()]
    for seq_dir in seq_dirs:
        try:
            save_bbox_grid_overlay(seq_dir, output_folder, cfg["BLOCK_GHW"])
            diffs = process_sequence(seq_dir, output_folder, metric=cfg["METRIC"], grayscale=cfg["GRAYSCALE"], block_hw=cfg["BLOCK_HW"], stride=cfg["STRIDE"])
            
            # save_diffs_pickle(diffs, "test.pkl")
            # diffs = load_diffs_pickle("test.pkl")

            ygrid, events = classify_events_from_diffs(diffs, cfg["METRIC"], expand_indices=6, block_hw=cfg["BLOCK_GHW"])

            #Hard-coded thresholds
            if cfg["METRIC"] == "ssim":
                p_thresh = 0.015
                plot_lim = 1.1
            elif cfg["METRIC"] == "mse":
                p_thresh = 0.0005
                plot_lim = 0.6
            elif cfg["METRIC"] == "mad":
                p_thresh = 0.008
                plot_lim = 0.8
            
            save_diffs(diffs, output_folder, events, seq_dir, cfg["BLOCK_GHW"])
            save_plot(seq_dir, output_folder, events, ygrid, plot_lim)
            save_movement_heatmap(seq_dir, output_folder, events, ygrid, p_thresh)

        except Exception as e:
            print(f"[{seq_dir.name}] Skipped due to error: {e}", file=sys.stderr)