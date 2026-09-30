"""Image sizing helpers for evaluation."""
import numpy as np
import utils
from torchvision.transforms.functional import resize as resize_tensor
from skimage.transform import resize

def resize_keep_aspect(image, target_res, pad=False, pytorch=True):
    """Resizes image to the target_res while keeping aspect ratio by cropping

    image: an 3d array with dims [channel, height, width]
    target_res: [height, width]
    pad: if True, will pad zeros instead of cropping to preserve aspect ratio
    """
    im_res = image.shape[-2:]

    resized_res = (int(np.ceil(im_res[1] * target_res[0] / target_res[1])),
                   int(np.ceil(im_res[0] * target_res[1] / target_res[0])))

    if pad:
        image = utils.pad_image(image, resized_res, pytorch=pytorch, stacked_complex=False)
    else:
        image = utils.crop_image(image, resized_res, pytorch=pytorch, stacked_complex=False)
    # print(image.shape, resized_res, target_res)

    # switch to numpy channel dim convention, resize, switch back
    if pytorch:
        image = resize_tensor(image, target_res, antialias=True)
        return image
    else:
        image = np.transpose(image, axes=(1, 2, 0))
        image = resize(image, target_res, mode='reflect')
        return np.transpose(image, axes=(2, 0, 1))

def pad_crop_to_res(image, target_res, pytorch=True):
    """Pads with 0 and crops as needed to force image to be target_res

    image: an array with dims [..., channel, height, width]
    target_res: [height, width]
    """
    return utils.crop_image(utils.pad_image(image,
                                            target_res, pytorch=pytorch, stacked_complex=False),
                            target_res, pytorch=pytorch, stacked_complex=False)
