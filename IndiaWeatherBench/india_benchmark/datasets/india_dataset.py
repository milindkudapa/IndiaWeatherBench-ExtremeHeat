import os
import h5py
import torch
import numpy as np
from torch.utils.data import Dataset
from glob import glob


class IndiaDataset(Dataset):
    def __init__(
        self,
        dataset_path,
        variables,
        norm_params,
        lead_time=6,
        data_freq=6,
        n_input_steps=1,
        n_output_steps=1,
        predict_diff=False,
        return_filename=False,
        sidecar_path=None,
    ):
        """
        Args:
            dataset_path (str): Path to the Zarr dataset.
            variables (list): List of variables to extract (e.g., ["temp", "precip"]).
            start_date (str): Start date for the dataset (e.g., "2000-01-01").
            end_date (str): End date for the dataset (e.g., "2010-12-31").
            lat_range (slice): Latitude range to crop. Default is slice(6, 36.72).
            lon_range (slice): Longitude range to crop. Default is slice(66.5, 97.25).
            spatial_resolution (float): Spatial resolution for grid. Default is 0.12.
            lead_time (int): Lead time (in hours) to define the target sample.
            data_transform (callable): Transformation function applied to the data.
        """
        self.variables = variables
        self.transform_mean = norm_params['mean']
        self.transform_std = norm_params['std']
        self.transform_diff_mean = norm_params['diff_mean']
        self.transform_diff_std = norm_params['diff_std']
        self.lead_time = lead_time
        self.data_freq = data_freq
        self.lead_time_steps = lead_time // data_freq
        self.n_input_steps = n_input_steps
        self.n_output_steps = n_output_steps
        self.predict_diff = predict_diff
        self.return_filename = return_filename
        # Optional directory of companion h5 files (same basenames) holding extra variables, e.g. the
        # ERA5-Land fields. A variable present in the companion file takes precedence over the main file.
        self.sidecar_path = sidecar_path
        h5_files = glob(os.path.join(dataset_path, "*.h5"))
        self.h5_files = sorted(h5_files)
        self.check_time_gaps()

    def check_time_gaps(self):
        """Fail if consecutive files are not data_freq hours apart. Windows are built from index-adjacent
        files, so a missing file silently turns a 6 h target into a 12 h (or longer) one. The original
        extraction of the train split lost 6,269 of 26,300 files this way (replication/results/
        pipeline_gap_audit.md). Set IWB_ALLOW_TIME_GAPS=1 to bypass for the old, gapped trees."""
        import re, datetime
        stamps = []
        for f in self.h5_files:
            m = re.match(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})\.h5$", os.path.basename(f))
            if m is None:
                return  # unknown naming scheme, nothing to check
            y, mo, d, h = map(int, m.groups())
            stamps.append(datetime.datetime(y, mo, d) + datetime.timedelta(hours=self.data_freq * h))
        step = datetime.timedelta(hours=self.data_freq)
        gaps = sum(1 for a, b in zip(stamps, stamps[1:]) if b - a != step)
        if gaps and os.environ.get("IWB_ALLOW_TIME_GAPS", "") != "1":
            raise RuntimeError(
                f"{os.path.dirname(self.h5_files[0])}: {gaps} of {len(stamps) - 1} consecutive file pairs "
                f"are not {self.data_freq} h apart; the split is incomplete. Repair it (see replication/scripts/"
                f"repair_train_split.sbatch) or set IWB_ALLOW_TIME_GAPS=1 to train on it anyway."
            )
    
    def normalize(self, sample):
        # sample: (n, channel, latitude, longitude)
        return (sample - self.transform_mean[None, :, None, None]) / self.transform_std[None, :, None, None]
    
    def normalize_diff(self, sample):
        # sample: (n, channel, latitude, longitude)
        return (sample - self.transform_diff_mean[None, :, None, None]) / self.transform_diff_std[None, :, None, None]
   
    def get_ids(self, ids, transform=True):
        all_frames = []
        for i in ids:
            frame_data = []
            with h5py.File(self.h5_files[i], "r") as f:
                if self.sidecar_path:
                    with h5py.File(os.path.join(self.sidecar_path, os.path.basename(self.h5_files[i])), "r") as g:
                        for var in self.variables:
                            frame_data.append((g if var in g else f)[var][()])
                else:
                    for var in self.variables:
                        frame_data.append(f[var][()])
            all_frames.append(np.stack(frame_data, axis=0))
        all_frames = torch.from_numpy(np.stack(all_frames, axis=0))
        return self.normalize(all_frames) if transform else all_frames

    def __len__(self):
        # Ensure we have a valid pair (current, future) for each sample.
        return len(self.h5_files) - self.lead_time_steps * (self.n_input_steps + self.n_output_steps - 1)

    def __getitem__(self, idx):
        """
        Allows random access by returning a pair (X, Y), where X is the data at the current time
        and Y is the data at the time offset by the lead time.
        """
        ids = range(idx, idx + self.n_input_steps + self.n_output_steps)
        sample_seq = self.get_ids(ids, transform=False)
        filenames = [self.h5_files[i] for i in ids]
        X = torch.as_tensor(sample_seq[:self.n_input_steps]).float()
        X = self.normalize(X)
        
        if not self.predict_diff:
            Y = torch.as_tensor(sample_seq[self.n_input_steps::]).float()
            Y = self.normalize(Y)
        else:
            Y = torch.as_tensor(sample_seq[self.n_input_steps:] - sample_seq[self.n_input_steps - 1:-1]).float()
            Y = self.normalize_diff(Y)

        if self.return_filename:
            return X, Y, filenames
        else:
            return X, Y


# dataset = IndiaDataset(
#     dataset_path="/eagle/MDClimSim/tungnd/data/imdaa/imdaa_bench_incremental.zarr",
#     variables=['APCP', 'TMP', 'TMP_prl','UGRD', 'UGRD_prl','VGRD','PRMSL'],
#     start_date="2000-01-01",
#     end_date="2017-12-31",
#     lead_time=6,
# )
# with np.load('/eagle/MDClimSim/tungnd/data/imdaa/normalization_parameters.npz', allow_pickle=True) as data:
#     mean_dict = data["mean"].item()
#     std_dict = data["std"].item()
#     log_mean_dict = data["log_mean"].item()
#     log_std_dict = data["log_std"].item()
# dataset.set_norm_params(mean_dict, std_dict, log_mean_dict, log_std_dict)
# print(dataset.channel_mapping)
# print(dataset.transform_channel_mapping)
# print('norm params: ', dataset.transform_mean, dataset.transform_std)
# print('log norm params: ', dataset.transform_log_mean, dataset.transform_log_std)
# x, y = dataset[0]
# print(x.shape, y.shape)
# print('normalized x: ', x[:, 0, :])
# print('denormalized x: ', dataset.denormalize(x)[:, 0, :])
# for c in dataset.channel_mapping:
#     print(c)
#     print(x[dataset.channel_mapping[c]])
#     print('='*50)