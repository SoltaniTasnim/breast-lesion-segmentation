from pathlib import Path             # Work with file and folder paths.
import matplotlib.pyplot as plt      # Create and display figures.
from PIL import Image                # Open image files using Pillow.

project = Path(__file__).resolve().parent  # Get the folder containing this script.


def find_file(name):                       # Define a function that finds a file by its exact name.
    matches = list(project.rglob(name))     # Search the project folder and all its subfolders.
    if len(matches) != 1:                  # Check whether there are zero matches or multiple copies.
        raise SystemExit(f"Expected one copy of {name}, found {len(matches)}.")  # Stop and explain the problem.
    return matches[0]                      # Return the path of the only matching file.


case_id = "0002-l"  # Choisit la paire à afficher en gardant le suffixe -l ou -r.
ultrasound = Image.open(find_file(f"bus_{case_id}.png")).convert("L")  # Ouvre l’échographie correspondant à cet identifiant.
mask = Image.open(find_file(f"mask_{case_id}.png")).convert("L")  # Ouvre le masque avec le même identifiant.

print("Ultrasound size:", ultrasound.size)  # Print the ultrasound width and height in pixels.
print("Mask size:", mask.size)              # Print the mask width and height in pixels.

fig, axes = plt.subplots(1, 3, figsize=(11, 4))  # Create 1 row of 3 panels in a figure 11 inches wide and 4 inches tall.
axes[0].imshow(ultrasound, cmap="gray")          # Display the ultrasound in the first panel.
axes[0].set_title("Ultrasound")                 # Label the first panel.

axes[1].imshow(mask, cmap="gray")       # Display the reference mask in the second panel.
axes[1].set_title("Reference mask")    # Label the second panel.

axes[2].imshow(ultrasound, cmap="gray")  # Display the ultrasound again as the base for the overlay.
if ultrasound.size == mask.size:       # Only overlay the contour if width and height both match.
    axes[2].contour(mask, levels=[128], colors=["red"], linewidths=1.5)  # Draw the boundary between black and white mask regions.
    axes[2].set_title("Ultrasound + lesion outline")  # Label the overlay panel.
else:  # Handle the case where the image and mask have different dimensions.
    axes[2].set_title("Overlay skipped: sizes differ")  # Explain why the third panel has no outline.

for ax in axes:           # Go through all three panels.
    ax.axis("off")        # Hide the coordinate axes in each panel.

plt.tight_layout()        # Adjust spacing so the panels and titles fit.
plt.show()                # Open the figure window.