import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
import main as base


def thin_flag(mask, thin_width_px=2, ratio=0.10):
    g = np.ascontiguousarray(mask > 0.5)
    if not g.any():
        return 0.0
    w = 2.0 * distance_transform_edt(g)
    return 1.0 if (w[g] <= thin_width_px).mean() >= ratio else 0.0


_orig_create = base.create_dataset


def weighted_create(args):
    dl = _orig_create(args)
    w = float(getattr(args, 'thin_sample_weight', 3.0))
    if args.phase == 'train' and w > 1.0:
        ds = dl.dataset
        weights = []
        for i in range(len(ds)):
            lab = ds[i]['label'][0].numpy()
            weights.append(w if thin_flag(lab) else 1.0)
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / weights.mean()
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.from_numpy(weights), num_samples=len(ds), replacement=True)
        dl.dataloader = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_threads)
    return dl


base.create_dataset = weighted_create
_orig_build = base.build_model


def build(args):
    model, criterion = _orig_build(args)
    thin = np.zeros((64, 64), np.uint8); thin[5:58, 8:9] = 1
    wide = np.zeros((64, 64), np.uint8); wide[5:58, 8:40] = 1
    assert thin_flag(thin) == 1.0 and thin_flag(wide) == 0.0
    assert thin_flag(np.zeros((8, 8))) == 0.0
    print('B1-OVERSAMPLE PASS: thin-flag correct (thin=1, wide=0, empty=0)')
    return model, criterion


if __name__ == '__main__':
    parser = argparse.ArgumentParser(parents=[base.get_args_parser()])
    parser.add_argument('--thin_sample_weight', type=float, default=3.0)
    args = parser.parse_args()
    base.build_model = build
    base.main(args)
