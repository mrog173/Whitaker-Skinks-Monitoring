from Utils.io_helpers import select_folder, load_config
from Utils.roi_select import annotate_sequences
from Utils.change_detection import *
from datetime import datetime
import os
from pathlib import Path

import time

def main(cfg: dict):
    #Folder selection
    folder = select_folder(title="Please select the directory of video folders.")
    print(f"{len(os.listdir(folder))} folders found.")

    #Create output folder if it isn't there
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_folder = Path.cwd() / "Outputs" / ts
    output_folder.mkdir(parents=True, exist_ok=True)

    #Region of interest selection
    annotate_sequences(folder, output_folder)

    #Apply change detection to all videos
    start = time.perf_counter()
    process_all_sequences(folder, output_folder, cfg)

    print("All videos processed!", cfg["METRIC"], cfg["STRIDE"])
    end = time.perf_counter()
    print(f"Elapsed time: {end - start:.4f} seconds")

if __name__ == "__main__":
    config = load_config()
    main(config)