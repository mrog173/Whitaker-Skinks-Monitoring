import pickle
from pathlib import Path

def save_diffs_pickle(diffs, out_path):
    """
    Saves the differences to a PKL file so we can skip computation to 
    debug later stages of the pipeline.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(diffs, f, protocol=pickle.HIGHEST_PROTOCOL)

def load_diffs_pickle(path):
    """
    Load the differences from PKL.
    """
    with open(path, "rb") as f:
        return pickle.load(f)