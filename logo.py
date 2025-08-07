# Takes an RBGA png image and creates a sequence of images by replacing every
# gold (#FFD700) pixel with a rainbow gradient. Also fades the image in and
# out by varying alpha.
#
# Each pixel in the input image is a (red, green, blue, alpha) tuple and
# each tuple entry is a byte. The colors of the rainbow, from red to magenta,
# are defined in the 8-bit RGB color space as follows:
#
# COLOR      (R,   G,   B)
# -----    ---------------
# Red      (255,   0,   0)
# Yellow   (255, 255,   0)
# Green    (  0, 255,   0)
# Cyan     (  0, 255, 255)
# Blue     (  0,   0, 255)
# Magenta  (255,   0, 255)
#
# We can define the "8-bit RBG rainbow spectrum" as a 256*6 = 1536
# point sequence with six sections, proceeding from red to yellow,
# yellow to green, ..., blue to magenta, and magenta back to red, as
# follows:

# Sections:
# 0: red to yellow   (   255, 0->255,      0)      0- 255
# 1: yellow to green (255->0,    255,      0)    256- 511
# 2: green to cyan   (     0,    255, 0->255)    512- 767
# 3: cyan to blue    (     0, 255->0,    255)    768-1023
# 4: blue to magenta (0->255,      0,    255)   1024-1279
# 5: magenta to red  (   255,      0, 255->0)   1280-1535

# This is useful for producing a rainbow gradient: e.g, pixels in
# column i get the color corresponding to the ith (R, G, B) tuple in
# the sequence. One can further animate this gradient by shifting it
# left over time: pixels in column i can get color i at time 0, color
# i+1 at time t+1, and so on.

# That is what this program does: it takes an input RGBA png image and
# produces a sequence of images. In the first image, the leftmost
# column containing the chroma key gets each pixel whose color matches
# the chroma key with color(0) = (255, 0, 0), then the next column
# gets the chroma key replaced with color(1) = (255, 1, 0). In the
# next image, the first chroma key column gets color(1), the second
# gets color(2), and so on.

# Finally, alpha is varied over time to make the image fade in and
# out.

# The ultimate intention is to superimpose the produced sequence of
# images onto a different video. One can do this with ffmpeg as
# follows:

# ffmpeg -loop 1 -i path/to/image_sequence/frame_%04d.png -i input_video.mp4 -filter_complex "[1:v][0:v]overlay=shortest=1" -c:a copy output_video.mp4

# (This works well as long as the input image and the output video
# share the same width and height dimensions)

import argparse
import os
from copy import deepcopy
from pathlib import Path
from typing import Final

import numpy as np
from PIL import Image

# types
type RGBPixel = tuple[np.uint8, np.uint8, np.uint8]

# constants
MAX_BYTE_VALUE: Final[int] = 255
NUM_BYTE_VALUES: Final[int] = MAX_BYTE_VALUE + 1
NUM_RAINBOW_POINTS: Final[int] = NUM_BYTE_VALUES * 6
ZERO_FILL_LENGTH: Final[int] = len(str(NUM_RAINBOW_POINTS - 1))
RAINBOW_STEP: int = 2
NUM_FRAMES: Final[int] = NUM_RAINBOW_POINTS // RAINBOW_STEP
LOOP_PATTERN_LENGTH: Final[int] = NUM_FRAMES // 4


def load_image(image_path: Path) -> Image.Image:
    """
    Load an image from the given path.

    Args:
        image_path (Path): The file path to the input PNG image.

    Returns:
        Image.Image: The loaded PIL image.
    """
    return Image.open(image_path)


def rainbow_color(offset: int) -> RGBPixel:
    """
    Generate a color in the rainbow spectrum based on an offset value.

    Args:
        offset (int): An integer offset determining the color in the
                      8-bit RGB rainbow continuum.

    Returns:
        RGBPixel: A tuple representing the RGB values of the generated color.
    """
    assert offset >= 0 and offset < NUM_RAINBOW_POINTS

    section = offset // NUM_BYTE_VALUES
    index = offset % NUM_BYTE_VALUES
    color = (np.uint8(0), np.uint8(0), np.uint8(0))

    if offset < NUM_BYTE_VALUES:
        # Red to Yellow
        color = (np.uint8(MAX_BYTE_VALUE), np.uint8(index), np.uint8(0))
    elif offset < 2 * NUM_BYTE_VALUES:
        # Yellow to Green
        color = (
            np.uint8(MAX_BYTE_VALUE - index),
            np.uint8(MAX_BYTE_VALUE),
            np.uint8(0),
        )
    elif offset < 3 * NUM_BYTE_VALUES:
        # Green to Cyan
        color = (np.uint8(0), np.uint8(MAX_BYTE_VALUE), np.uint8(index))
    elif offset < 4 * NUM_BYTE_VALUES:
        # Cyan to Blue
        color = (
            np.uint8(0),
            np.uint8(MAX_BYTE_VALUE - index),
            np.uint8(MAX_BYTE_VALUE),
        )
    elif offset < 5 * NUM_BYTE_VALUES:
        # Blue to Magenta
        color = (np.uint8(index), np.uint8(0), np.uint8(MAX_BYTE_VALUE))
    else:
        # Magenta to Red
        color = (
            np.uint8(MAX_BYTE_VALUE),
            np.uint8(0),
            np.uint8(MAX_BYTE_VALUE - index),
        )

    return color


def get_alpha_for_frame(frame: int) -> np.uint8:
    """
    Calculate the alpha transparency for a given frame in the animation loop.

    Args:
        frame (int): The frame number within one loop pattern cycle.

    Returns:
        np.uint8: Alpha value representing the transparency of pixels.
    """
    assert frame >= 0 and frame < LOOP_PATTERN_LENGTH

    NUM_PATTERN_SECTIONS = 4
    FRAMES_PER_SECTION = LOOP_PATTERN_LENGTH // NUM_PATTERN_SECTIONS
    section_index = frame // FRAMES_PER_SECTION
    section_offset = frame % FRAMES_PER_SECTION

    alpha = np.uint8(0)

    if section_index < 2:
        # Fully opaque for the first two sections
        alpha = np.uint8(MAX_BYTE_VALUE)
    elif section_index < 3:
        # Transitioning to transparent in the third section
        alpha = np.uint8(
            MAX_BYTE_VALUE * (1 - section_offset / (FRAMES_PER_SECTION - 1))
        )
    else:
        # Transitioning back to opaque in the fourth section
        alpha = np.uint8(MAX_BYTE_VALUE * (section_offset / (FRAMES_PER_SECTION - 1)))

    return alpha


def animate_vertical_rainbow_spectrum(
    img_array: np.ndarray, chroma_key: RGBPixel, output_dir: Path
) -> None:
    """
    Generate frames for a rainbow gradient animation by replacing
    pixels of the specified chroma key color with colors from the
    rainbow spectrum and varying transparency.

    Args:
        img_array (np.ndarray): The input image as an RGBA numpy array.
        chroma_key (RGBPixel): The RGB tuple representing the key color to replace.
        output_dir (Path): The directory path where frames will be saved.
    """
    height, width, num_channels = img_array.shape
    assert num_channels == 4

    def get_first_col_with_chroma_key_color() -> int:
        for col in range(width):
            for row in range(height):
                red, green, blue, _ = tuple(img_array[row][col])
                if (red, green, blue) == chroma_key:
                    return col
        return width

    start_col = get_first_col_with_chroma_key_color()

    for frame in range(NUM_FRAMES):
        color_array = deepcopy(img_array)
        offset = (frame * RAINBOW_STEP) % NUM_RAINBOW_POINTS

        for col in range(start_col, width):
            rainbow_col = rainbow_color(offset)

            for row in range(height):
                red, green, blue, alpha = tuple(img_array[row][col])

                if (red, green, blue) == chroma_key:
                    red, green, blue = rainbow_col
                    alpha = get_alpha_for_frame(frame % LOOP_PATTERN_LENGTH)
                    color_array[row][col] = (red, green, blue, alpha)

            offset = (offset + RAINBOW_STEP) % NUM_RAINBOW_POINTS

        colored_image = Image.fromarray(color_array)
        output_path = output_dir / f"frame_{str(frame).zfill(ZERO_FILL_LENGTH)}.png"
        colored_image.save(output_path)


def main() -> None:
    """
    Main function to process an input image and generate a sequence of
    animated frames with rainbow gradient effect.

    The program expects two mandatory command line arguments:
    -i [input png file] : Path to the input PNG file.
    -d [output directory]: Directory where output frames will be saved.

    An optional argument is available for specifying the chroma key color:
    -k [chroma_key]     : Hexadecimal color code (e.g., "FFD700") to replace in the image.
    """
    parser = argparse.ArgumentParser(
        description="Generate rainbow gradient animation from an image."
    )
    parser.add_argument(
        "-i", "--input", type=Path, required=True, help="Input PNG image path"
    )
    parser.add_argument(
        "-d",
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for frames",
    )
    parser.add_argument(
        "-k",
        "--chroma_key",
        type=str,
        default="FFD700",
        help="Hexadecimal color code (e.g., FFD700) to replace in the image",
    )

    args = parser.parse_args()

    input_image_path = args.input
    output_dir = args.output_dir
    chroma_key_hex = args.chroma_key

    if not input_image_path.is_file():
        raise FileNotFoundError(f"Input image file does not exist: {input_image_path}")

    # Validate and parse the chroma key hexadecimal value
    if len(chroma_key_hex) != 6 or not all(
        c in "0123456789ABCDEFabcdef" for c in chroma_key_hex
    ):
        raise ValueError(
            f"Invalid chroma key format: {chroma_key_hex}. Must be a 6-digit hexadecimal value."
        )

    # Convert the hexadecimal string to an RGB tuple
    red_key = np.uint8(int(chroma_key_hex[0:2], 16))
    green_key = np.uint8(int(chroma_key_hex[2:4], 16))
    blue_key = np.uint8(int(chroma_key_hex[4:6], 16))
    chroma_key = (red_key, green_key, blue_key)
    # chroma_key = (np.uint8(r), np.uint8(g), np.uint8(b))

    input_image = load_image(input_image_path)

    if input_image.mode != "RGBA":
        raise RuntimeError(f"Expected an RGBA image, got {input_image.mode} instead")

    img_array = np.array(input_image)

    output_dir.mkdir(parents=True, exist_ok=True)

    animate_vertical_rainbow_spectrum(img_array, chroma_key, output_dir)


if __name__ == "__main__":
    main()
