"""stats: aggregations along axes, positions (NumPy lesson 2).

Conventions for all functions in this file:
- A colour image is a uint8 array of shape (height, width, 3), a grey image of shape (height, width).
- Pay attention to the TYPE of the result: a NumPy array, a Python int, a Python float, a tuple or a dict,
  as written in the docstring. Convert NumPy numbers with int(...) or float(...).
- A function never changes its input.
"""
import numpy as np


def histogram(grey):
    """Count how many pixels have every value 0 - 255.

    Parameters
        grey: uint8 array of shape (h, w).
    Returns
        A NumPy integer array of shape (256,): element v is the number of pixels with value v
        (0 if no pixel has that value). The sum of the result is h * w.
    """
    flat=grey.flatten()
    grey_count=np.zeros((256,),dtype=np.int64)
    value,frequency=np.unique(flat,return_counts=True)
    grey_count[value]=frequency
    return grey_count



def channel_means(image):
    """The mean value of every channel of a colour image.

    Parameters
        image: uint8 array of shape (h, w, 3).
    Returns
        A NumPy float array of shape (3,): [mean of red, mean of green, mean of blue], over all pixels,
        rounded to 2 decimals.
    """
    red_av, green_av, blue_av = image[:, :, 0].mean(), image[:, :, 1].mean(), image[:, :, 2].mean()
    return np.array([red_av,green_av,blue_av]).round(2)



def brightness_stats(grey):
    """Summary statistics of a grey image.

    Parameters
        grey: uint8 array of shape (h, w).
    Returns
        A dict with exactly the keys 'min', 'max', 'mean', 'median' and 'std', computed over all pixels:
        'min' and 'max' as Python ints; 'mean', 'median' and 'std' as Python floats rounded to 2 decimals.
        'std' is the population standard deviation (NumPy's default, ddof=0).
        Example: {'min': 3, 'max': 250, 'mean': 127.41, 'median': 126.0, 'std': 73.9}
    """
    dict_brstats = {'min' : int(np.min(grey)), 
                   'max' : int(np.max(grey)), 
                   'mean' : round(float(np.mean(grey)),2), 
                   'median' : round(float(np.median(grey)),2),
                   'std' : round(float(np.std(grey)),2)}
    return dict_brstats


def auto_contrast(image):
    """Stretch every channel separately so that it uses the full range 0 - 255.

    Parameters
        image: uint8 array, colour (h, w, 3) or grey (h, w) (a grey image has one channel).
    Returns
        A new uint8 array, same shape. For every channel separately, with min and max of THAT channel:
        new = (old - min) / (max - min) * 255, rounded with np.round. So the smallest value of a channel becomes 0
        and the largest 255. A channel in which all values are equal (max == min) stays unchanged.
        Use keepdims or broadcasting, no loop over the channels.
    """
    converted_image     = image.astype(np.int16)

    min_value           = converted_image.min(axis=(0,1), keepdims=True)
    max_value           = converted_image.max(axis=(0,1), keepdims=True)

    denom               = max_value - min_value

    new_image           = np.where(
        denom != 0,
        ((converted_image - min_value) / np.where(denom == 0, 1, denom)) * 255,
        converted_image
    )

    return np.round(new_image, 0).astype(np.uint8)


def difference(a, b):
    """How different are two images: the mean absolute difference per value.

    Parameters
        a, b: uint8 arrays with the same shape, colour or grey.
    Returns
        A Python float rounded to 2 decimals: the mean of |a - b| over all values (all pixels and channels).
        0.0 for two identical images. Watch out: subtracting uint8 values wraps around.
    Raises
        ValueError if the shapes differ.
    """
    if a.shape != b.shape:
        raise ValueError("images need to be the same shape")
    a_converted = a.astype(np.int16)
    b_converted = b.astype(np.int16)
    return round(float(np.mean(np.abs(a_converted-b_converted))),2)

def brightest_block(grey, size):
    """Find the brightest square block of a grey image.

    The idea: cut the image into square blocks of size x size pixels, like the squares of a chessboard, compute
    the mean value of every block, and return the POSITION of the block with the highest mean.

    Parameters
        grey: uint8 array of shape (h, w).
        size: an integer >= 1: the width and the height of one block, in pixels.
    Returns
        A tuple (block_row, block_column) of two Python ints, counted in BLOCKS, not in pixels:
        (0, 0) is the top-left block, (0, 1) the block to the right of it, (1, 0) the block below it.
        Block (r, c) covers the pixel rows r * size .. (r + 1) * size - 1
        and the pixel columns c * size .. (c + 1) * size - 1.
    Rules
        - The image contains h // size rows of blocks and w // size columns of blocks. Pixel rows at the bottom
          and pixel columns at the right that do not fill a complete block are ignored.
        - If several blocks have the same highest mean, return the first one, reading row by row
          (left to right, then top to bottom).
    Example, size = 2, an image of 5 rows and 6 columns:
            [[  0,   0,  10,  10,  50,  50],
             [  0,   0,  10,  10,  50,  50],          block means (2 rows of 3 blocks):
             [ 90,  90,  20,  20,   0,   0],              [[ 0, 10, 50],
             [ 90,  90,  20,  20,   0,   0],               [90, 20,  0]]
             [255, 255, 255, 255, 255, 255]]
        The last row does not fill a complete block and is ignored. The highest mean (90) is in block row 1,
        block column 0: the result is (1, 0).
    How (no loops):
        1. Keep only the complete blocks: grey[:rows * size, :columns * size].
        2. reshape to (rows, size, columns, size): axis 0 = block row, axis 1 = pixel row inside the block,
           axis 2 = block column, axis 3 = pixel column inside the block.
        3. The mean over the axes 1 and 3 gives an array of shape (rows, columns) with the block means.
        4. argmax gives the position of the maximum in the flattened array; np.unravel_index turns it into
           (block_row, block_column).
    Raises
        ValueError if size < 1, or if the image is smaller than one block (size > h or size > w).
    """
    h, w = grey.shape
    if (size < 1) or (size > h) or (size > w):
        raise ValueError

    block_r, block_c    = h // size, w // size
    complete_grey       = grey[:block_r * size, :block_c * size]
    reshaped_grey       = complete_grey.reshape(block_r, size, block_c, size)
    mean_grey           = reshaped_grey.mean(axis=(1,3))
    block_max           = np.unravel_index(mean_grey.argmax(), mean_grey.shape)

    return block_max
