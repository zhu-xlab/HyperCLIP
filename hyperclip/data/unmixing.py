"""Hyperspectral unmixing benchmarks (paper, Table II): Samson, Jasper Ridge, Urban.

All pixels are harmonized to the common 10 nm grid once, at construction time.
Attributes used by ``scripts/eval_unmixing.py``:
    cube        [N, 211] float  harmonized pixel spectra
    masks       [N, 211] bool   band-availability masks
    abundances  [N, K]   float  ground-truth abundances
"""

from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset

from .preprocessing import resample_to_10nm_grid

SAMSON_WAVELENGTHS_UM = np.array([
    400.938721, 404.152496, 407.366302, 410.580048, 413.793854, 417.007629,
    420.221405, 423.435181, 426.648956, 429.862732, 433.076508, 436.290314,
    439.504089, 442.717865, 445.931641, 449.145416, 452.359192, 455.572968,
    458.786774, 462.000549, 465.214325, 468.428101, 471.641876, 474.855652,
    478.069427, 481.283234, 484.497009, 487.710785, 490.924561, 494.138336,
    497.352112, 500.565887, 503.779694, 506.993439, 510.207245, 513.421021,
    516.634766, 519.848572, 523.062378, 526.276123, 529.489929, 532.703674,
    535.917480, 539.131226, 542.345032, 545.558838, 548.772583, 551.986389,
    555.200134, 558.413940, 561.627686, 564.841492, 568.055298, 571.269043,
    574.482849, 577.696594, 580.910400, 584.124146, 587.337952, 590.551758,
    593.765503, 596.979309, 600.193054, 603.406860, 606.620605, 609.834412,
    613.048157, 616.261963, 619.475769, 622.689514, 625.903320, 629.117065,
    632.330872, 635.544617, 638.758423, 641.972229, 645.185974, 648.399780,
    651.613525, 654.827332, 658.041077, 661.254883, 664.468689, 667.682434,
    670.896240, 674.109985, 677.323792, 680.537537, 683.751343, 686.965149,
    690.178894, 693.392700, 696.606445, 699.820251, 703.033997, 706.247803,
    709.461548, 712.675354, 715.889160, 719.102905, 722.316711, 725.530457,
    728.744263, 731.958008, 735.171814, 738.385620, 741.599365, 744.813171,
    748.026917, 751.240723, 754.454468, 757.668274, 760.882080, 764.095825,
    767.309631, 770.523376, 773.737183, 776.950928, 780.164734, 783.378540,
    786.592285, 789.806030, 793.019836, 796.233643, 799.447388, 802.661194,
    805.874939, 809.088745, 812.302490, 815.516296, 818.730103, 821.943848,
    825.157654, 828.371399, 831.585205, 834.798950, 838.012756, 841.226562,
    844.440308, 847.654114, 850.867859, 854.081665, 857.295410, 860.509216,
    863.723022, 866.936768, 870.150574, 873.364319, 876.578125, 879.791870,
    883.005676, 886.219421, 889.433228, 892.647034, 895.860779, 899.074585,
], dtype=np.float32) / 1000.0

JASPER_WAVELENGTHS_UM = np.array([
    369.850006, 379.690002, 389.529999, 399.369995, 409.209991, 419.059998,
    428.910004, 438.760010, 448.609985, 458.459991, 468.309998, 478.170013,
    488.019989, 497.880005, 507.739990, 517.599976, 527.469971, 537.330017,
    547.200012, 557.070007, 566.940002, 576.809998, 586.679993, 596.559998,
    606.429993, 616.309998, 626.190002, 636.070007, 645.960022, 655.840027,
    665.729980, 675.619995, 664.140015, 673.719971, 683.299988, 692.880005,
    702.460022, 712.039978, 721.630005, 731.210022, 740.799988, 750.380005,
    759.969971, 769.559998, 779.140015, 788.729980, 798.320007, 807.909973,
    817.500000, 827.090027, 836.679993, 846.280029, 855.869995, 865.469971,
    875.059998, 884.659973, 894.250000, 903.849976, 913.450012, 923.049988,
    932.640015, 942.239990, 951.849976, 961.450012, 971.049988, 980.650024,
    990.250000, 999.859985, 1009.460022, 1019.070007, 1028.680054, 1038.280029,
    1047.890015, 1057.500000, 1067.109985, 1076.719971, 1086.329956, 1095.939941,
    1105.550049, 1115.160034, 1124.780029, 1134.390015, 1144.010010, 1153.619995,
    1163.239990, 1172.859985, 1182.469971, 1192.089966, 1201.709961, 1211.329956,
    1220.949951, 1230.569946, 1240.189941, 1249.819946, 1259.439941, 1269.060059,
    1254.319946, 1264.280029, 1274.239990, 1284.199951, 1294.150024, 1304.109985,
    1314.069946, 1324.030029, 1333.989990, 1343.949951, 1353.910034, 1363.869995,
    1373.819946, 1383.780029, 1393.739990, 1403.699951, 1413.660034, 1423.609985,
    1433.569946, 1443.530029, 1453.489990, 1463.439941, 1473.400024, 1483.359985,
    1493.310059, 1503.270020, 1513.229980, 1523.180054, 1533.140015, 1543.099976,
    1553.050049, 1563.010010, 1572.969971, 1582.920044, 1592.880005, 1602.829956,
    1612.790039, 1622.739990, 1632.699951, 1642.650024, 1652.609985, 1662.560059,
    1672.520020, 1682.469971, 1692.430054, 1702.380005, 1712.339966, 1722.290039,
    1732.250000, 1742.199951, 1752.150024, 1762.109985, 1772.060059, 1782.020020,
    1791.969971, 1801.920044, 1811.880005, 1821.829956, 1831.780029, 1841.729980,
    1851.689941, 1861.640015, 1871.589966, 1881.540039, 1878.300049, 1888.339966,
    1898.390015, 1908.430054, 1918.459961, 1928.500000, 1938.530029, 1948.560059,
    1958.589966, 1968.619995, 1978.640015, 1988.670044, 1998.689941, 2008.699951,
    2018.719971, 2028.729980, 2038.739990, 2048.750000, 2058.760010, 2068.760010,
    2078.770020, 2088.770020, 2098.770020, 2108.760010, 2118.760010, 2128.750000,
    2138.739990, 2148.719971, 2158.709961, 2168.689941, 2178.669922, 2188.649902,
    2198.629883, 2208.600098, 2218.570068, 2228.540039, 2238.510010, 2248.479980,
    2258.439941, 2268.399902, 2278.360107, 2288.320068, 2298.270020, 2308.219971,
    2318.169922, 2328.120117, 2338.070068, 2348.010010, 2357.949951, 2367.889893,
    2377.830078, 2387.760010, 2397.689941, 2407.620117, 2417.550049, 2427.479980,
    2437.399902, 2447.320068, 2457.239990, 2467.159912, 2477.080078, 2486.989990,
    2496.899902, 2506.810059,
], dtype=np.float32) / 1000.0


class UnmixingDataset(Dataset):
    """Harmonize every pixel of an unmixing scene and keep its abundances."""

    def __init__(self, cube, wavelengths, abundances, name):
        super().__init__()
        print(f"Harmonizing {name}: {cube.shape[0]} pixels, {cube.shape[1]} bands ...")

        pixels, masks = [], []
        for i in range(cube.shape[0]):
            s, m = resample_to_10nm_grid(wavelengths, torch.from_numpy(cube[i]).float())
            pixels.append(s)
            masks.append(m)

        self.cube = torch.stack(pixels).float()
        self.masks = torch.stack(masks).bool()
        self.abundances = abundances
        assert self.cube.shape[0] == self.abundances.shape[0]

        self.num_endmembers = self.abundances.shape[1]

    def __len__(self):
        return len(self.cube)

    def __getitem__(self, idx):
        return {
            "spectrum": self.cube[idx],
            "mask": self.masks[idx],
            "abundance": torch.from_numpy(self.abundances[idx]).float(),
        }


class SamsonDataset(UnmixingDataset):
    """Samson (156 bands, 401-889 nm), 3 endmembers: soil, tree, water."""

    def __init__(self, cube_mat, gt_mat):
        cube = sio.loadmat(cube_mat)["V"].T.astype(np.float32)
        abundances = sio.loadmat(gt_mat)["A"].T.astype(np.float32)
        super().__init__(cube, SAMSON_WAVELENGTHS_UM, abundances, "Samson")


class JasperDataset(UnmixingDataset):
    """Jasper Ridge (198 selected AVIRIS bands), 4 endmembers: tree, water, soil, road."""

    def __init__(self, cube_mat, gt_mat):
        cube_data = sio.loadmat(cube_mat)
        band_indices = cube_data["SlectBands"].squeeze()
        cube = cube_data["Y"].T.astype(np.float32)[:, band_indices]
        abundances = sio.loadmat(gt_mat)["A"].T.astype(np.float32)
        super().__init__(cube, JASPER_WAVELENGTHS_UM[band_indices], abundances, "Jasper Ridge")


class UrbanDataset(UnmixingDataset):
    """Urban (162 HYDICE bands), 6-endmember ground truth: asphalt, grass, tree, roof, metal, dirt."""

    def __init__(self, cube_mat, gt_mat):
        cube_data = sio.loadmat(cube_mat)
        band_indices = cube_data["SlectBands"].squeeze()
        cube = cube_data["Y"].T.astype(np.float32)
        wavelengths = (np.linspace(400, 2500, 210) / 1000)[band_indices]
        abundances = sio.loadmat(gt_mat)["A"].T.astype(np.float32)
        super().__init__(cube, wavelengths, abundances, "Urban")


# File locations relative to <data_root>/
UNMIXING_DATASETS = {
    "samson": (SamsonDataset, ["samson/Data_Matlab/samson_1.mat", "samson/GroundTruth/end3.mat"]),
    "jasper": (JasperDataset, ["jasper_ridge/jasperRidge2_F224_2.mat", "jasper_ridge/GroundTruth/end4.mat"]),
    "urban": (UrbanDataset, ["urban/Urban_R162.mat", "urban/groundTruth_Urban_end6/end6_groundTruth.mat"]),
}


def build_unmixing_dataset(name, data_root):
    cls, files = UNMIXING_DATASETS[name]
    return cls(*[str(Path(data_root) / f) for f in files])
