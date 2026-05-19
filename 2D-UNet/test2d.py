import os
import argparse
import torch
import numpy as np
import nibabel as nib
from tqdm import tqdm

from networks.net_factory import net_factory
from utils.val_2d import test_single_volume, calculate_metric_percase


parser = argparse.ArgumentParser()

DEFAULT_DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
parser.add_argument('--root_path', type=str, default=DEFAULT_DATA_ROOT, help='dataset root')
parser.add_argument('--exp', type=str, default='supervised', help='experiment name')
parser.add_argument('--model', type=str, default='unet', help='model name')
parser.add_argument('--num_classes', type=int, default=2)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--patch_size', type=list, default=[256,256])

FLAGS = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = FLAGS.gpu

snapshot_path = "./logs/model/supervised/{}".format(FLAGS.exp)
test_save_path = "./logs/model/supervised/{}/predictions".format(FLAGS.exp)

if not os.path.exists(test_save_path):
    os.makedirs(test_save_path)


def test_calculate_metric():

    model = net_factory(
        net_type=FLAGS.model,
        in_chns=1,
        class_num=FLAGS.num_classes
    )

    save_model_path = os.path.join(
        snapshot_path,
        '{}_best_model.pth'.format(FLAGS.model)
    )

    model.load_state_dict(torch.load(save_model_path))
    print("init weight from {}".format(save_model_path))

    model.cuda()
    model.eval()

    with open(FLAGS.root_path + '/test.txt', 'r') as f:
        image_list = f.readlines()[1:]

    def resolve_image_path(path):
        if os.path.exists(path):
            return path
        return os.path.join(FLAGS.root_path, "images", os.path.basename(path))

    def resolve_mask_path(path):
        if os.path.exists(path):
            return path
        filename = os.path.basename(path)
        candidate = os.path.join(FLAGS.root_path, "masks", filename)
        if os.path.exists(candidate):
            return candidate
        image_id = filename.replace(".nii.gz", "").replace("cyst_", "")
        if "_" in image_id:
            prefix, number = image_id.split("_", 1)
            number = number.lstrip("0") or "0"
            fallback_name = f"cyst_{prefix}_{number}.nii.gz"
            fallback = os.path.join(FLAGS.root_path, "masks", fallback_name)
            if os.path.exists(fallback):
                return fallback
        return candidate

    image_list = [item.strip().split(',') for item in image_list]

    total_metric = 0
    loader = tqdm(image_list)

    for sample in loader:

        image_path, mask_path = sample
        image_path = resolve_image_path(image_path)
        mask_path = resolve_mask_path(mask_path)

        image = nib.load(image_path).get_fdata()
        label = nib.load(mask_path).get_fdata()

        image = np.expand_dims(image, axis=0)
        label = np.expand_dims(label, axis=0)

        image = torch.from_numpy(image).float()
        label = torch.from_numpy(label).long()
        
        metric_i = test_single_volume(
            image,
            label,
            model,
            classes=FLAGS.num_classes,
            patch_size=FLAGS.patch_size
        )

        metric_i = np.array(metric_i)

        total_metric += metric_i

    avg_metric = total_metric / len(image_list)

    print("Average metric:", avg_metric)

    return avg_metric


if __name__ == '__main__':

    metric = test_calculate_metric()

    print(metric)
