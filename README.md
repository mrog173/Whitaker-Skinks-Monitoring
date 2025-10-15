# Automated Activity Monitoring of Cryptic Species in a Zoo Environment

Inference code for the paper *"Automated Activity Monitoring of Cryptic Species in a Zoo Environment"*, accepted to Intelligent Visual Computing New Zealand (IVCNZ) 2025, authored by Mitchell Rogers, Junhong Zhao, Simon Eyre, Bing Xue, and Mengjie Zhang.

This is the inference version of the code, intended to be used to analyse sequences of videos collected by cameras looking over the skink habitats, and produce heatmaps, activity plots, and csv files for further analysis. One example video, recorded by the Swann cameras is provided at the following link: [Example sequences](https://www.dropbox.com/scl/fi/77kpdc1iip0jyy790loio/Test_sequences.zip?rlkey=aoausutif422ujpqjidmfsa1z&st=gkb6hobt&dl=0).

## Installation

The scripts provided require a recent version of Python and a few libraries that can be downloaded through the terminal/command line. Any recent version of Python (>3.9) should be fine, and it may be easier to run the code using an editor like Visual Studio Code.
First, find which Python versions are installed:

```bash
py -0
```

Next, install the packages using the selected version, for example python 3.13-64 bit:

```bash
py -3.13-64 -m pip install matplotlib numpy PyYAML tqdm opencv-python
```

## Data Preparation and Running the Code

Folders of videos should be placed in a folder that can be selected when running the script. For example, this folder on the right containing 3 sequences. Each folder should contain an uninterrupted sequence of video, for example, four videos spanning from 2 am to 6 am on the same day. If the videos are interrupted, this may cause a false positive activity detection when they jump.

![Example of the expected folder structure](Images/Folders.png)
*Example of the expected folder structure*

After preparing the folder, the main.py file can be run, either using an editor like Visual Studio Code, or from the command line like below from the folder containing the code and components:

```bash
py -3.13-64 main.py
```

## Region Selection

![Image annotation interface with a green box drawn over the walkable tank area.](Images/Annotation.jpg)
*Image annotation interface with a green box drawn over the walkable tank area.*

The cameras can be knocked or moved slightly, so when running the script, the first step is to define a region of interest. This script will loop through the videos in the folder you have selected and take the first frame from the videos in each folder. You will need to provide a rough bounding box for the ground area of the tank. The first mouse click gives you one corner, and the second click gives the diagonally opposite corner. If the point or box does not look good, you can press “R” to reset, and press “S” to save the box when you are happy with this. The boxes do not need to be perfect, in some cases the tanks can appear to be at an angle, or edges are not straight due to camera distortion but try to fit in all the walkable space. This helps to reduce the number of false positives.

## Activity Detection

After the regions of interest has been defined for the video sequences, the script will loop through each folder and make a CSV file for each sequence. It will also save an activity plot like below, showing the areas predicted to have skink activity.

![Activity plot](Images/Activity.png)
*Example activity plot with the blue being automatically detected skink activities, and green being the lighting changes. The points show the “similarity” of blocks in the images, and the sparse patches of points can be visually interpreted as where there is skink activity, while the dense peaks are more characteristic of the lighting changes (global changes).*

## Outputs

Each time the script is run, a folder will be created in the outputs folder, with the following files:

- **Boxes.json:** This records the details of the boxes labelled in the first stage.

- **Still images of each sequence:** These images are saved so we can use them to plot the heatmaps later.

- **Heatmaps:** For each sequence, a heatmap is overlayed on the image to show the areas of the image where activity was detected most often.

- **CSV files:** For each sequence, a CSV file is saved, where each row corresponds to the change between frames: timestamp, the classification result of activity, the global change between frames, and the changes between each block of the grid.

- **Activity graphs:** These plot the predicted activity of the skink over the video time.

![Heatmap plot](Images/heatmap.jpg)
*Example heatmap for one video showing where the skink was most active over the 58 minutes.*

## Citation

To cite this method please use the following reference.

```BibTeX
<bibtex coming soon>
```

## Acknowledgements

We would like to thank [Wellington Zoo](https://wellingtonzoo.com/) for their support and expertise provided throughout the project.
