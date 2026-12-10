"""Shared code from train/GSL_train.ipynb and train/GSLInference.ipynb (OSRR replication).

Logic follows the notebooks; changes: Google-Drive paths -> local data/ folder, the per-pixel
Python loops (encounter mask, wind half-plane marking) are vectorised with identical output,
and samples are cached to .npz so training/evaluation do not rebuild them.
"""
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
TARGET = (279, 279)

TRAIN_TRIALS = [("normalcondition", e) for e in range(1, 61)]          # notebook: epoch_range = 60
TEST_TRIALS = ([("normalcondition", e) for e in (61, 62, 63, 64)] +    # stable wind, unseen
               [("windchange", e) for e in (70, 71, 72, 73, 74, 75, 76, 77)])  # changing wind


# ----------------------------------------------------------------------------- file readers
def read_map_file(file_path):
    with open(file_path, "r") as f:
        lines = f.readlines()
    resolution = float(lines[0].split(": ")[1])
    width = int(lines[1].split(": ")[1])
    height = int(lines[2].split(": ")[1])
    origin_x = float(lines[4].split(": ")[1])
    origin_y = float(lines[5].split(": ")[1])
    i0 = lines.index("Data:\n") + 1
    data = []
    for line in lines[i0:]:
        data.extend([float(v) for v in line.split()])
    data = np.array(data, dtype=np.float32).reshape((height, width))
    return resolution, width, height, data, {"x": origin_x, "y": origin_y}


def read_tf(file_path):
    with open(file_path, "r") as f:
        lines = f.readlines()
    for k, line in enumerate(lines):
        if "translation:" in line:
            x = float(lines[k + 1].split(": ")[1])
            y = float(lines[k + 2].split(": ")[1])
        if "rotation:" in line:
            X = float(lines[k + 1].split(": ")[1])
            Y = float(lines[k + 2].split(": ")[1])
            Z = float(lines[k + 3].split(": ")[1])
            W = float(lines[k + 4].split(": ")[1])
    return x, y, X, Y, Z, W


def convert_coordinates(x, y, resolution, origin):
    return round((x - origin["x"]) / resolution), round((y - origin["y"]) / resolution)


def sensor_direction_in_world(x, y, z, w, a):
    r = R.from_quat([x, y, z, w])
    d = r.apply(np.array([np.cos(a), np.sin(a), 0]))
    return np.arctan2(d[1], d[0])


def mark_wind_direction(array, radians):
    """Vectorised version of the notebook's double loop (same result)."""
    pos = np.argwhere(array == 1)
    if len(pos) == 0:
        raise ValueError("Array must contain exactly one '1'.")
    px, py = pos[0]
    wv = np.array([np.sin(radians), np.cos(radians)])
    I, J = np.indices(array.shape)
    dot = (I - px) * wv[0] + (J - py) * wv[1]
    out = np.where(dot < 0, -1.0, 1.0)
    out[px, py] = array[px, py]
    return out


def sorted_files(folder, pattern):
    # the notebooks use plain sorted(); keep it (lexicographic; trials have < 10 encounters)
    return sorted([f for f in os.listdir(folder) if re.match(pattern, f)])


# ----------------------------------------------------------------------------- one trial
def build_trial(cond, epoch):
    """Return the list of samples of one trial, as in SegmentationDataset.__init__ (no rotation).

    Each sample: dict(x=[3,279,279] float32, gt=[279,279], h, w, res, origin, gas=(x,y), k=encounter#)
    """
    folder = os.path.join(DATA, cond, f"epoch{epoch}")
    map_files = sorted_files(folder, r"^map_proceeded_\d+\.txt$")
    map_files_origin = sorted_files(folder, r"^map\d+\.txt$")
    label_files = sorted_files(folder, r"^label\d+\.txt$")
    wind_files = sorted_files(folder, r"^wind_\d+\.txt$")
    tf_files = sorted_files(folder, r"^baselink_to_map_\d+\.txt$")
    gx, gy, *_ = read_tf(os.path.join(folder, "gassource_baselink_to_map.txt"))
    samples = []
    for j in range(len(map_files)):
        res, width, height, data, origin = read_map_file(os.path.join(folder, map_files[j]))
        padding = ((0, TARGET[0] - data.shape[0]), (0, TARGET[1] - data.shape[1]))
        padded_map = np.pad(data, padding, mode="constant", constant_values=-1.0)
        encounters = (padded_map == 233).astype(int)
        _, _, _, data_o, origin_o = read_map_file(os.path.join(folder, map_files_origin[j]))
        padded_map_origin = np.pad(data_o, padding, mode="constant", constant_values=-1.0)
        if j < len(label_files):
            _, _, _, lab, _ = read_map_file(os.path.join(folder, label_files[j]))
            padded_label = np.pad(lab, padding, mode="constant", constant_values=0.0)
        else:
            padded_label = np.zeros(TARGET, np.float32)
        mappath = os.path.join(folder, map_files[j])
        windmap = np.zeros(TARGET)
        for h in range(j + 1):
            windpath = os.path.join(folder, wind_files[h])
            tfpath = os.path.join(folder, tf_files[h])
            with open(windpath) as f:
                wind = f.readlines()[0]
            if wind == "0,0":
                windmap1 = np.zeros(TARGET)
            else:
                r2, w2, h2, d2, o2 = read_map_file(mappath)
                windmap1 = np.zeros_like(d2)
                x, y, X, Y, Z, W = read_tf(tfpath)
                xm, ym = convert_coordinates(x, y, r2, o2)
                if 0 <= xm < w2 and 0 <= ym < h2:
                    windmap1[ym, xm] = 1
                else:
                    print(f"Warning: Coordinate ({xm}, {ym}) is out of bounds for map size ({w2}, {h2}).")
                pad2 = ((0, TARGET[0] - windmap1.shape[0]), (0, TARGET[1] - windmap1.shape[1]))
                pw = np.pad(windmap1, pad2, mode="constant", constant_values=0)
                ang = -np.radians(int(wind.split(",")[1]))
                windmap1 = mark_wind_direction(pw, sensor_direction_in_world(X, Y, Z, W, ang))
            windmap = windmap + windmap1
        x3 = np.stack([padded_map_origin, windmap, encounters], axis=0).astype(np.float32)
        x2 = np.stack([padded_map, windmap], axis=0).astype(np.float32)  # 2-channel variant
        samples.append(dict(x=x3, x2=x2, gt=padded_label.astype(np.float32), h=height, w=width, res=res,
                            origin=(origin["x"], origin["y"]), gas=(gx, gy), k=j + 1,
                            trial=f"{cond}/epoch{epoch}"))
    return samples


def split_groups(groups):
    """GSL_train.ipynb split: GroupShuffleSplit(test_size=0.2, random_state=42) on the 4x-augmented set."""
    from sklearn.model_selection import GroupShuffleSplit
    g4 = list(groups) + list(groups) * 3
    sp = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, va = next(sp.split(X=range(len(g4)), groups=g4))
    return tr, va, sorted(set(np.array(g4)[va].tolist()))


def load_trials(trials, cache):
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return list(z["samples"])
    out = []
    for cond, e in trials:
        out.extend(build_trial(cond, e))
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, samples=np.array(out, dtype=object))
    return out


class GSLDataset(torch.utils.data.Dataset):
    """SegmentationDataset: originals + rot90 k=1,2,3 copies; group label = trial number."""

    def __init__(self, samples, groups):
        xs = [s["x"] for s in samples]
        gts = [s["gt"] for s in samples]
        self.x, self.gt, self.group_labels = list(xs), list(gts), list(groups)
        for k in (1, 2, 3):
            self.x += [np.rot90(a, k=k, axes=(1, 2)).copy() for a in xs]
            self.gt += [np.rot90(a, k=k).copy() for a in gts]
        self.group_labels += self.group_labels * 3

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]), torch.from_numpy(self.gt[i])


# ----------------------------------------------------------------------------- model / loss
class CustomLoss(nn.Module):
    def __init__(self, positive_weight=1.0):
        super().__init__()
        self.positive_weight = positive_weight
        self.ce = nn.BCELoss(reduction="none")

    def forward(self, output, target):
        output = torch.clamp(output, 0, 1)
        target = torch.clamp(target, 0, 1)
        ce = self.ce(output, target)
        mask = target != 0
        weighted = ce * self.positive_weight * (target ** 0.2)
        return torch.where(mask, weighted, ce).mean()


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy = x2.size()[2] - x1.size()[2]
        dx = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super().__init__()
        self.n_channels, self.n_classes, self.bilinear = n_channels, n_classes, bilinear
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return torch.sigmoid(self.outc(x))
