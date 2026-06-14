"""
[file]          physical_augmentation.py
[description]   Unified physical preprocessing and augmentation for SDAN.

                ISS: informative subcarrier selection
                TDA: time-frequency diversity with multi-window STFT
                MDA: motion-aware data augmentation
"""

import numpy as np
from scipy import signal
from scipy.ndimage import zoom


WINDOW_RATIOS = (0.5, 1.0, 2.0)


def compute_motion_statistic(channel_data):
    """Variance-based motion statistic."""
    return float(np.var(channel_data))


def iss_k_selection(csi_amp, k=6):
    """
    ISS-K: divide all CSI channels into K sub-bands and select the
    highest-motion-statistic channel from each sub-band.
    """
    t = csi_amp.shape[0]
    data_flat = csi_amp.reshape(t, -1)
    n_channels = data_flat.shape[1]

    ms_values = np.array([
        compute_motion_statistic(data_flat[:, ch])
        for ch in range(n_channels)
    ])

    band_size = n_channels // k
    selected_indices = []
    for i in range(k):
        start = i * band_size
        end = start + band_size if i < k - 1 else n_channels
        local_ms = ms_values[start:end]
        best_local_idx = np.argmax(local_ms)
        selected_indices.append(start + best_local_idx)

    return selected_indices, ms_values


def apply_highpass(x, sample_rate, highpass_hz):
    """Butterworth highpass to remove static reflections."""
    if highpass_hz <= 0 or len(x) <= 27:
        return x
    nyquist = sample_rate / 2.0
    sos = signal.butter(4, highpass_hz / nyquist, btype='highpass', output='sos')
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def generate_spectrogram(channel_data, sample_rate=1000, nperseg=256,
                         noverlap_ratio=0.9, nfft=None, max_freq_hz=60.0,
                         highpass_hz=0.0):
    """Generate an STFT power spectrogram from one CSI time series."""
    x = channel_data.astype(np.float32)
    x = x - np.mean(x)

    if highpass_hz > 0:
        x = apply_highpass(x, sample_rate, highpass_hz)

    noverlap = int(nperseg * noverlap_ratio)
    if nfft is None:
        nfft = nperseg

    f, _, zxx = signal.stft(
        x,
        fs=sample_rate,
        window='hann',
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
    )

    spectrum = np.abs(zxx) ** 2
    freq_mask = f <= max_freq_hz
    spectrum = spectrum[freq_mask, :]

    return spectrum.astype(np.float32)


def align_time_bins(spectrum, target_time_bins):
    """Resize time axis to fixed length via interpolation."""
    if spectrum.shape[1] == target_time_bins:
        return spectrum
    zoom_factor = (1.0, target_time_bins / spectrum.shape[1])
    return zoom(spectrum, zoom_factor, order=1).astype(np.float32)


def process_sample_iss6_tda(csi_amp, k=6, base_nperseg=256,
                            sample_rate=1000, nfft=None,
                            max_freq_hz=60.0, highpass_hz=0.0,
                            output_time_bins=128):
    """
    ISS-K + TDA-3 pipeline for one sample.

    For each selected channel, generate three spectrograms with window sizes
    0.5x, 1.0x, and 2.0x of base_nperseg.
    """
    t = csi_amp.shape[0]
    data_flat = csi_amp.reshape(t, -1)

    max_nperseg = max(16, int(base_nperseg * max(WINDOW_RATIOS)))
    if nfft is None:
        nfft = max_nperseg
    else:
        nfft = max(nfft, max_nperseg)

    selected_indices, ms_values = iss_k_selection(csi_amp, k=k)
    spectrograms = []
    window_info = []

    for ch_idx in selected_indices:
        channel_data = data_flat[:, ch_idx]

        for ratio in WINDOW_RATIOS:
            nperseg = max(16, int(base_nperseg * ratio))
            spec = generate_spectrogram(
                channel_data,
                sample_rate=sample_rate,
                nperseg=nperseg,
                noverlap_ratio=0.9,
                nfft=nfft,
                max_freq_hz=max_freq_hz,
                highpass_hz=highpass_hz,
            )
            if output_time_bins > 0:
                spec = align_time_bins(spec, output_time_bins)

            spectrograms.append(spec)
            window_info.append({
                'channel': ch_idx,
                'ratio': ratio,
                'nperseg': nperseg,
            })

    spectrograms = np.array(spectrograms)
    metadata = {
        'selected_channels': np.array(selected_indices),
        'window_ratios': np.array([w['ratio'] for w in window_info]),
        'window_sizes': np.array([w['nperseg'] for w in window_info]),
        'motion_statistics': ms_values,
    }
    return spectrograms, metadata


def detect_motion_period(spectrogram, threshold_quantile=0.5):
    """
    Detect motion period from a spectrogram by computing per-frame energy.
    """
    if spectrogram.ndim == 3:
        frame_energy = np.sum(spectrogram, axis=(0, 1))
    else:
        frame_energy = np.sum(spectrogram, axis=0)

    threshold = np.quantile(frame_energy, threshold_quantile)
    motion_mask = frame_energy > threshold
    return motion_mask, frame_energy


def motion_aware_random_erasing(spectrogram, motion_mask, rng,
                                max_erase_ratio=0.3):
    """MRE: mask a random portion within the detected motion period."""
    spec = spectrogram.copy()
    time_len = spec.shape[-1]

    motion_indices = np.where(motion_mask)[0]
    if len(motion_indices) < 2:
        return spec

    motion_start = motion_indices[0]
    motion_end = motion_indices[-1]
    motion_len = motion_end - motion_start + 1

    erase_len = max(1, int(rng.uniform(0.1, max_erase_ratio) * motion_len))
    max_start = motion_end - erase_len + 1
    if max_start <= motion_start:
        erase_start = motion_start
    else:
        erase_start = rng.integers(motion_start, max_start + 1)

    erase_end = min(erase_start + erase_len, time_len)
    spec[..., erase_start:erase_end] = 0.0
    return spec


def motion_aware_random_shifting(spectrogram, motion_mask, rng):
    """MRS: circularly shift a spectrogram while preserving motion structure."""
    spec = spectrogram.copy()
    time_len = spec.shape[-1]

    motion_indices = np.where(motion_mask)[0]
    if len(motion_indices) < 2:
        return spec

    motion_start = motion_indices[0]
    motion_end = motion_indices[-1]

    left_margin = motion_start
    right_margin = time_len - 1 - motion_end

    if left_margin == 0 and right_margin == 0:
        return spec

    shift = int(rng.integers(-left_margin, right_margin + 1))
    if shift == 0:
        return spec

    return np.roll(spec, shift, axis=-1)


class MDATransform:
    """
    Motion-aware data augmentation transform using MRS and MRE.
    """

    def __init__(self, mre_prob=0.5, mrs_prob=0.5,
                 max_erase_ratio=0.3,
                 motion_threshold_quantile=0.5,
                 seed=None):
        self.mre_prob = mre_prob
        self.mrs_prob = mrs_prob
        self.max_erase_ratio = max_erase_ratio
        self.motion_threshold_quantile = motion_threshold_quantile
        self.rng = np.random.default_rng(seed)

    def __call__(self, spectrogram):
        motion_mask, _ = detect_motion_period(
            spectrogram, self.motion_threshold_quantile
        )

        if self.rng.random() < self.mrs_prob:
            spectrogram = motion_aware_random_shifting(
                spectrogram, motion_mask, self.rng
            )

        if self.rng.random() < self.mre_prob:
            spectrogram = motion_aware_random_erasing(
                spectrogram, motion_mask, self.rng,
                max_erase_ratio=self.max_erase_ratio,
            )

        return spectrogram


class MDADataset:
    """
    Wrapper dataset that applies MDA augmentation on-the-fly.
    """

    def __init__(self, data_x, data_y, mda_transform=None, augment_copies=0):
        self.data_x = data_x
        self.data_y = data_y
        self.mda_transform = mda_transform
        self.augment_copies = augment_copies

        if augment_copies > 0 and mda_transform is not None:
            self.total_len = len(data_x) * (1 + augment_copies)
        else:
            self.total_len = len(data_x)

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        original_idx = idx % len(self.data_x)
        is_augmented = idx >= len(self.data_x)

        x = self.data_x[original_idx]
        y = self.data_y[original_idx]

        if is_augmented and self.mda_transform is not None:
            x = self.mda_transform(x)

        return x, y
