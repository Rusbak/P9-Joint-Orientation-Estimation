import numpy as np
from scipy.signal import stft, convolve
from pyvoicebox import v_fxpefac

def _extract_voiced_regions(left, right, fs, threshold=0.5):
    """
    Detect voiced regions using PEFAC and extract them from both channels.

    Returns
    -------
    left_voiced : np.ndarray
    right_voiced : np.ndarray
    voiced_segments : list of tuple
        Detected (start_time, end_time) intervals in seconds.
    """

    _, times_left, probability_left = v_fxpefac(left, fs)
    _, times_right, probability_right = v_fxpefac(right, fs)

    if not np.allclose(times_left, times_right):
        raise ValueError("PEFAC returned different time grids for the two channels.")

    # Combine voicing estimates from both channels
    probability = np.maximum(probability_left, probability_right)

    # Detect voiced frames
    voiced = probability >= threshold

    # Find contiguous voiced regions
    transitions = np.diff(
        np.concatenate(([False], voiced, [False])).astype(int)
    )
    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]

    if len(times_left) < 2:
        return np.array([]), np.array([]), [], times_left, probability

    frame_hop = np.median(np.diff(times_left))

    # Merge regions separated by short gaps
    max_gap_frames = int(round(0.05 / frame_hop))
    segments = []

    for start, end in zip(starts, ends):
        if segments and start - segments[-1][1] <= max_gap_frames:
            segments[-1] = (segments[-1][0], end)
        else:
            segments.append((start, end))

    # Remove very short regions
    min_frames = int(np.ceil(0.02 / frame_hop))
    segments = [
        (start, end)
        for start, end in segments
        if end - start >= min_frames
    ]

    # Convert frame indices to sample indices and extract audio
    left_parts = []
    right_parts = []
    voiced_segments = []

    for start, end in segments:
        start_time = float(times_left[start])
        end_time = float(times_left[end - 1] + frame_hop)

        start_sample = max(0, int(round(start_time * fs)))
        end_sample = min(len(left), int(round(end_time * fs)))

        if end_sample <= start_sample:
            continue

        left_parts.append(left[start_sample:end_sample])
        right_parts.append(right[start_sample:end_sample])
        voiced_segments.append((start_time, end_time))

    if not left_parts:
        return np.array([]), np.array([]), [], times_left, probability

    return (
        np.concatenate(left_parts),
        np.concatenate(right_parts),
        voiced_segments,
        times_left,
        probability,
    )

def detect_voiced_regions(
    signal,
    fs,
    threshold=0.5,
    merge_gap_seconds=0.05,
    min_segment_seconds=0.02,
):
    """
    Detect voiced regions in a binaural signal using PEFAC.

    Parameters
    ----------
    signal : np.ndarray
        Binaural audio with shape (2, samples).
    fs : int
        Sampling frequency.
    threshold : float
        Minimum PEFAC voicing probability for a frame to be considered voiced.
    merge_gap_seconds : float
        Maximum gap between voiced regions to merge.
    min_segment_seconds : float
        Minimum duration of a voiced region.

    Returns
    -------
    segments : list of tuple
        List of (start_time, end_time) pairs in seconds.
    """

    signal = np.asarray(signal)

    if signal.ndim != 2 or signal.shape[0] != 2:
        raise ValueError("Expected binaural signal with shape (2, samples).")

    # Run PEFAC independently on both channels
    _, times_left, probability_left = v_fxpefac(signal[0], fs)
    _, times_right, probability_right = v_fxpefac(signal[1], fs)

    # Combine the two voicing estimates
    probability = np.maximum(probability_left, probability_right)

    # Identify voiced frames
    voiced = probability >= threshold

    # Find the start and end indices of voiced regions
    transitions = np.diff(
        np.concatenate(([False], voiced, [False])).astype(int)
    )

    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]

    segments = list(zip(starts, ends))

    if len(times_left) < 2:
        return []

    frame_hop = np.median(np.diff(times_left))

    # Merge regions separated by short gaps
    max_gap_frames = int(round(merge_gap_seconds / frame_hop))

    merged_segments = []

    for start, end in segments:
        if (
            merged_segments
            and start - merged_segments[-1][1] <= max_gap_frames
        ):
            merged_segments[-1] = (
                merged_segments[-1][0],
                end,
            )
        else:
            merged_segments.append((start, end))

    # Remove regions that are too short
    min_frames = int(np.ceil(min_segment_seconds / frame_hop))

    merged_segments = [
        (start, end)
        for start, end in merged_segments
        if end - start >= min_frames
    ]

    # Convert frame indices to time intervals
    voiced_regions = [
        (
            float(times_left[start]),
            float(times_left[end - 1] + frame_hop),
        )
        for start, end in merged_segments
    ]

    return voiced_regions

def _ensure_one_second(signal, fs):
    """
    Trim or zero-pad a 1-D signal to exactly one second.
    """

    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    target_length = int(fs)

    if target_length <= 0:
        raise ValueError("fs must be a positive sampling frequency.")

    if signal.size > target_length:
        return signal[:target_length]
    
    if signal.size < target_length:
        return np.pad(signal, (0, target_length - signal.size))
    
    return signal


def find_voiced_segments(
    pefac_times,
    pefac_probability,
    threshold=0.5,
    merge_gap_seconds=0.05,
    min_segment_seconds=0.02,
):
    """
    Find voiced segments from PEFAC frame-level probabilities.

    Returns:
        segments: list of (start_time, end_time) tuples.
    """

    pefac_times = np.asarray(pefac_times)
    pefac_probability = np.asarray(pefac_probability)

    if len(pefac_times) < 2:
        raise ValueError("Not enough PEFAC frames.")

    # Estimate PEFAC frame hop duration.
    frame_hop = np.median(np.diff(pefac_times))

    # Binary voiced/unvoiced classification.
    voiced = pefac_probability >= threshold

    # Identify consecutive voiced regions.
    transitions = np.diff(
        np.concatenate(([False], voiced, [False])).astype(int)
    )

    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]

    segments = list(zip(starts, ends))

    # Merge regions separated by short gaps.
    max_gap_frames = int(
        round(merge_gap_seconds / frame_hop)
    )

    merged = []

    for start, end in segments:

        if merged and start - merged[-1][1] <= max_gap_frames:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    # Remove very short segments.
    min_frames = int(
        np.ceil(min_segment_seconds / frame_hop)
    )

    merged = [
        (start, end)
        for start, end in merged
        if end - start >= min_frames
    ]

    # Convert frame indices to time.
    result = [
        (
            pefac_times[start],
            pefac_times[end - 1] + frame_hop
        )
        for start, end in merged
    ]

    return result


def plot_voiced_segments(
    signal,
    fs,
    pefac_times,
    pefac_probability,
    segments,
    threshold=0.5,
):
    time = np.arange(len(signal)) / fs

    fig, axes = plt.subplots(2, 1, figsize=(15, 8))

    # Waveform
    axes[0].plot(time, signal, linewidth=0.6)

    for i, (start, end) in enumerate(segments):
        axes[0].axvspan(
            start, end,
            alpha=0.25,
            label="Detected voiced segment" if i == 0 else None
        )

    axes[0].set_title("Original speech and detected voiced segments")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid()
    axes[0].legend()

    # PEFAC probabilities
    axes[1].plot(
        pefac_times,
        pefac_probability,
        marker=".",
        markersize=3
    )

    axes[1].axhline(
        threshold,
        linestyle="--",
        label="Voicing threshold"
    )

    axes[1].set_title("PEFAC voicing probability")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Probability")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid()
    axes[1].legend()

    plt.tight_layout()
    plt.show()

def extract_voiced_audio(
    left,
    right,
    fs,
    segments,
):
    """
    Extract and concatenate all detected voiced segments.

    Both channels use identical boundaries.
    """

    left_parts = []
    right_parts = []

    for start, end in segments:

        start_sample = max(0, int(round(start * fs)))
        end_sample = min(len(left), int(round(end * fs)))

        if end_sample <= start_sample:
            continue

        left_parts.append(left[start_sample:end_sample])
        right_parts.append(right[start_sample:end_sample])

    if not left_parts:
        raise ValueError("No voiced segments detected.")

    left_voiced = np.concatenate(left_parts)
    right_voiced = np.concatenate(right_parts)

    return np.stack([left_voiced, right_voiced])


def estimate_harmonic_frequency_mask(
    left,
    right,
    fs,
    voiced_segments,
    stft_n_fft=2048,
    stft_hop_length=512,
    threshold_db=-40.0,
):
    """
    Estimate a shared binaural frequency mask from voiced
    portions of the recording.

    Returns:
        frequencies
        mean_power
        power_db
        valid_frequency_mask
    """

    frequencies, times, left_stft = stft(
        left,
        fs=fs,
        window="boxcar",
        nperseg=stft_n_fft,
        noverlap=stft_n_fft - stft_hop_length,
        boundary=None,
        padded=False,
        scaling="spectrum",
    )

    _, _, right_stft = stft(
        right,
        fs=fs,
        window="boxcar",
        nperseg=stft_n_fft,
        noverlap=stft_n_fft - stft_hop_length,
        boundary=None,
        padded=False,
        scaling="spectrum",
    )

    # Identify STFT frames belonging to voiced segments.
    voiced_frames = np.zeros(len(times), dtype=bool)

    for start, end in voiced_segments:
        voiced_frames |= (times >= start) & (times < end)

    if not np.any(voiced_frames):
        raise ValueError("No voiced STFT frames available.")

    # Mean binaural power across voiced frames.
    binaural_power = (
        np.abs(left_stft) ** 2 +
        np.abs(right_stft) ** 2
    ) / 2.0

    mean_power = np.mean(
        binaural_power[:, voiced_frames],
        axis=1
    )

    # Convert to relative dB.
    max_power = np.max(mean_power)

    if max_power <= 0:
        raise ValueError("No measurable signal power.")

    power_db = 10.0 * np.log10(
        np.maximum(mean_power, 1e-20) / max_power
    )

    # Frequency bins containing sufficient energy.
    valid_frequency_mask = power_db >= threshold_db

    return (
        frequencies,
        mean_power,
        power_db,
        valid_frequency_mask,
    )


def plot_harmonic_frequency_mask(
    frequencies,
    mean_power,
    power_db,
    valid_frequency_mask,
    threshold_db=-40.0,
):

    fig, axes = plt.subplots(2, 1, figsize=(15, 9))

    axes[0].plot(
        frequencies,
        10 * np.log10(np.maximum(mean_power, 1e-20))
    )

    axes[0].set_title("Mean binaural power spectrum")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Power (dB)")
    axes[0].grid()

    axes[1].plot(frequencies, power_db, label="Relative power")

    axes[1].axhline(
        threshold_db,
        linestyle="--",
        color="red",
        label="Energy threshold"
    )

    axes[1].fill_between(
        frequencies,
        threshold_db,
        power_db,
        where=valid_frequency_mask,
        alpha=0.3,
        label="Retained frequencies"
    )

    axes[1].set_title("Harmonic frequency selection")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Relative power (dB)")
    axes[1].grid()
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    print(
        f"Retained frequency bins: "
        f"{np.sum(valid_frequency_mask)}/{len(frequencies)}"
    )

    print(
        f"Retained frequency range: "
        f"{frequencies[valid_frequency_mask].min():.1f} - "
        f"{frequencies[valid_frequency_mask].max():.1f} Hz"
    )

def interpolate_frequency_mask(
    mask_frequencies,
    power_db,
    feature_frequencies,
    threshold_db=-40.0,
):
    """
    Map the STFT-derived energy mask onto the feature FFT grid.
    """

    interpolated_power_db = np.interp(
        feature_frequencies,
        mask_frequencies,
        power_db,
        left=-200.0,
        right=-200.0,
    )

    return interpolated_power_db >= threshold_db

def _extract_binaural_features(
    left_spectrum,
    right_spectrum,
    frequencies,
    cutoff_hz=952.0,
    eps=0.1,
    max_inverse=10.0,
    valid_frequency_mask=None,
):
    """
    Extract the five feature channels from one pair of full-recording spectra.

    Returns an array with shape (5, frequency_bins), ready for nn.Conv1d.
    """
    # frequency masks
    low_mask = frequencies <= cutoff_hz
    high_mask = frequencies > cutoff_hz

    # ILD calculation (dB)
    magnitude_left = np.abs(left_spectrum)
    magnitude_right = np.abs(right_spectrum)

    ild = 20.0 * np.log10(
        (magnitude_left + 1e-10) / 
        (magnitude_right + 1e-10)
    )
    ild_low = np.where(low_mask, ild, 0.0)
    ild_high = np.where(high_mask, ild, 0.0)

    # ITD Calculation (seconds)
    phase_difference = np.angle(
        left_spectrum * np.conj(right_spectrum)
    )
    itd = np.zeros_like(phase_difference, dtype=np.float64)

    nonzero_frequency = frequencies > 0
    itd[nonzero_frequency] = (
        phase_difference[nonzero_frequency]
        / (2.0 * np.pi * frequencies[nonzero_frequency])
    )
    itd_low = np.where(low_mask, itd, 0.0)
    itd_high = np.where(high_mask, itd, 0.0)

    # inverse convolution
    if valid_frequency_mask is None:
        valid_frequency_mask = np.ones_like(frequencies, dtype=bool)

    # Reciprocal of ILD_low with numerical stabilization
    denominator = np.where(
        np.abs(ild_low) < eps,
        np.where(ild_low < 0.0, -eps, eps),
        ild_low,
    )

    inverse_ild_low = np.where(
        low_mask & valid_frequency_mask,
        1.0 / denominator,
        0.0,
    )

    inverse_ild_low = np.clip(
        inverse_ild_low,
        -max_inverse,
        max_inverse,
    )

    inverse_convolution = convolve(
        ild_high,
        inverse_ild_low,
        mode="same",
        method="auto",
    )

    features = np.stack(
        [ild_low, ild_high, itd_low, itd_high, inverse_convolution],
        axis=0,
    )

    # Remove frequency bins outside the harmonic speech range.
    features[:, ~valid_frequency_mask] = 0.0

    return features.astype(np.float32, copy=False)



def extract_takawale_roy_features(signal, fs, return_diagnostics=False):

    # Ensure one second
    left = _ensure_one_second(signal[0], fs)
    right = _ensure_one_second(signal[1], fs)

    # Detect and extract voiced regions
    left_voiced, right_voiced, voiced_segments, pefac_times, pefac_probability = (
        _extract_voiced_regions(left, right, fs)
    )

    if len(left_voiced) == 0:
        raise ValueError("PEFAC did not detect any voiced regions.")

    # Estimate harmonic frequency mask from original signal
    frequencies, mean_power, power_db, valid_frequency_mask = (
        estimate_harmonic_frequency_mask(
            left, right, fs, voiced_segments, threshold_db=-40.0
        )
    )

    # Calculate FFT of voiced audio
    left_spectrum = np.fft.rfft(left_voiced, norm="forward")
    right_spectrum = np.fft.rfft(right_voiced, norm="forward")

    feature_frequencies = np.fft.rfftfreq(
        len(left_voiced), d=1/fs
    )

    # Interpolate harmonic mask to feature frequency grid
    feature_mask = np.interp(
        feature_frequencies,
        frequencies,
        valid_frequency_mask.astype(float)
    ) >= 0.5

    # Extract features
    features = _extract_binaural_features(
        left_spectrum,
        right_spectrum,
        feature_frequencies,
        valid_frequency_mask=feature_mask
    )

    if return_diagnostics:
        diagnostics = {
            "left": left,
            "right": right,
            "left_voiced": left_voiced,
            "right_voiced": right_voiced,
            "voiced_segments": voiced_segments,
            "pefac_times": pefac_times,
            "pefac_probability": pefac_probability,
            "frequencies": frequencies,
            "mean_power": mean_power,
            "power_db": power_db,
            "valid_frequency_mask": valid_frequency_mask,
            "feature_frequencies": feature_frequencies,
            "feature_mask": feature_mask,
        }

        return features, diagnostics

    return features

#region Testing

def plot_pefac_diagnostics(diagnostics, fs):
    left = diagnostics["left"]
    right = diagnostics["right"]

    left_weighted = diagnostics["left_weighted"]
    right_weighted = diagnostics["right_weighted"]

    times = diagnostics["pefac_times"]
    probability = diagnostics["pefac_probability"]

    sample_probability = diagnostics["sample_voicing_probability"]

    sample_times = np.arange(len(left)) / fs

    fig, axes = plt.subplots(2, 1, figsize=(15, 9))

    # Left channel
    axes[0].plot(
        sample_times, left,
        label="Original", alpha=0.65
    )
    axes[0].plot(
        sample_times, left_weighted,
        label="PEFAC weighted", alpha=0.85
    )

    axes[0].set_title("Left channel")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid()
    axes[0].legend()

    # Right channel
    axes[1].plot(
        sample_times, right,
        label="Original", alpha=0.65
    )
    axes[1].plot(
        sample_times, right_weighted,
        label="PEFAC weighted", alpha=0.85
    )

    axes[1].set_title("Right channel")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid()
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    # Voicing probability
    plt.figure(figsize=(15, 4))

    plt.plot(times, probability, label="PEFAC frame probability")
    plt.plot(
        sample_times,
        sample_probability,
        label="Interpolated probability",
        alpha=0.7
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Voicing probability")
    plt.title("PEFAC voicing probability")
    plt.ylim(-0.05, 1.05)
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Numerical comparison
    for name, original, weighted in [
        ("Left", left, left_weighted),
        ("Right", right, right_weighted),
    ]:
        rms_original = np.sqrt(np.mean(original**2))
        rms_weighted = np.sqrt(np.mean(weighted**2))

        print(f"\n{name} channel:")
        print(f"Original RMS: {rms_original:.6f}")
        print(f"Weighted RMS: {rms_weighted:.6f}")
        print(f"RMS retention: {rms_weighted / (rms_original + 1e-12):.4f}")

    print("\nPEFAC probability:")
    print(f"Minimum: {np.min(sample_probability):.4f}")
    print(f"Maximum: {np.max(sample_probability):.4f}")
    print(f"Mean:    {np.mean(sample_probability):.4f}")
    print(f"Std:     {np.std(sample_probability):.4f}")
    print(f"Fraction below 0.1: {np.mean(sample_probability < 0.1):.2%}")


def inspect_features(features, frequencies, cutoff_hz=952.0):

    feature_names = [
        "ILD low",
        "ILD high",
        "ITD low",
        "ITD high",
        "Inverse convolution",
    ]

    masks = [
        frequencies <= cutoff_hz,
        frequencies > cutoff_hz,
        frequencies <= cutoff_hz,
        frequencies > cutoff_hz,
        np.ones_like(frequencies, dtype=bool),
    ]

    print("\n========== FEATURE STATISTICS ==========")

    for i, (name, mask) in enumerate(zip(feature_names, masks)):

        values = features[i, mask]

        print(f"\n{name}")
        print(f"  Min:    {np.min(values):.6f}")
        print(f"  Max:    {np.max(values):.6f}")
        print(f"  Mean:   {np.mean(values):.6f}")
        print(f"  Std:    {np.std(values):.6f}")
        print(f"  Median: {np.median(values):.6f}")
        print(f"  Zeros:  {np.mean(values == 0):.2%}")

    # Print selected frequency bins
    selected_frequencies = [
        100, 500, 952, 1000, 2000,
        4000, 8000, 12000, 20000
    ]

    print("\n========== SELECTED FREQUENCY BINS ==========")

    header = (
        f"{'Frequency':>10} | "
        + " | ".join(f"{name:>20}" for name in feature_names)
    )
    print(header)
    print("-" * len(header))

    for target_frequency in selected_frequencies:

        index = np.argmin(np.abs(frequencies - target_frequency))

        values = features[:, index]

        print(
            f"{frequencies[index]:10.1f} | "
            + " | ".join(f"{v:20.6f}" for v in values)
        )

    # Plot each feature separately
    fig, axes = plt.subplots(5, 1, figsize=(15, 14))

    for i, (ax, name) in enumerate(zip(axes, feature_names)):

        ax.plot(frequencies, features[i])
        ax.axvline(
            cutoff_hz,
            linestyle="--",
            color="red",
            label="Cutoff frequency"
        )

        ax.set_title(name)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Value")
        ax.grid()
        ax.legend()

    plt.tight_layout()
    plt.show()

def plot_preprocessed_signals(left, right, left_voiced, right_voiced, fs):
    fig, axes = plt.subplots(2, 2, figsize=(14, 7))

    # Original left channel
    t = np.arange(len(left)) / fs
    axes[0, 0].plot(t, left)
    axes[0, 0].set_title("Original left channel")
    axes[0, 0].set_xlabel("Time [s]")
    axes[0, 0].set_ylabel("Amplitude")

    # Original right channel
    axes[0, 1].plot(t, right)
    axes[0, 1].set_title("Original right channel")
    axes[0, 1].set_xlabel("Time [s]")
    axes[0, 1].set_ylabel("Amplitude")

    # Concatenated voiced left channel
    t_voiced = np.arange(len(left_voiced)) / fs
    axes[1, 0].plot(t_voiced, left_voiced)
    axes[1, 0].set_title("Voiced left channel")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("Amplitude")

    # Concatenated voiced right channel
    axes[1, 1].plot(t_voiced, right_voiced)
    axes[1, 1].set_title("Voiced right channel")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("Amplitude")

    for ax in axes.flat:
        ax.grid()

    plt.tight_layout()
    plt.show()

def plot_voiced_signal(left, fs, voiced_segments):
    t = np.arange(len(left)) / fs

    plt.figure(figsize=(14, 4))
    plt.plot(t, left, label="Original signal")

    for i, (start, end) in enumerate(voiced_segments):
        plt.axvspan(start / fs, end / fs, alpha=0.25,
                    label="Selected voiced region" if i == 0 else None)

    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.title("PEFAC-selected voiced regions")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    from matplotlib import pyplot as plt
    import h5py

    fs = 48000

    # Open HDF5 file 
    dataset_path = fr'D:\Python Projects\P9-Joint-Orientation-Estimation\DataGeneration\Datasets\TEST_KNOWN_UNKNOWN.h5'

    split = 'train'
    sample_index = 0

    with h5py.File(dataset_path, "r") as file:

        # Load one binaural signal: [2, T]
        signal = file[f"{split}/signals"][sample_index]

        # Load labels: [4]
        labels = file[f"{split}/labels"][:, sample_index]

    listener_abs_deg = np.rad2deg(
        np.arctan2(
            np.sin(labels[0]),
            np.cos(labels[0]),
    ))
    listener_rel_deg = np.rad2deg(
        np.arctan2(
            np.sin(labels[1]),
            np.cos(labels[1]),
    ))
    talker_abs_deg = np.rad2deg(
        np.arctan2(
            np.sin(labels[2]),
            np.cos(labels[2]),
    ))
    talker_rel_deg = np.rad2deg(
        np.arctan2(
            np.sin(labels[3]),
            np.cos(labels[3]),
    ))

    print("Signal shape:", signal.shape)
    print("Listener Abs.:", listener_abs_deg)
    print("Listener Rel.:", listener_rel_deg)
    print("Talker Abs:", talker_abs_deg)
    print("Talker Rel:", talker_rel_deg)

    # Extract features and diagnostics
    features, diagnostics = extract_takawale_roy_features(
        signal,
        fs,
        return_diagnostics=True
    )

    left = diagnostics["left"]
    right = diagnostics["right"]

    pefac_times = diagnostics["pefac_times"]
    pefac_probability = diagnostics["pefac_probability"]
    voiced_segments = diagnostics["voiced_segments"]

    left_voiced = diagnostics["left_voiced"]
    right_voiced = diagnostics["right_voiced"]

    # 1. Plot detected voiced regions
    plot_voiced_segments(
        left,
        fs,
        pefac_times,
        pefac_probability,
        voiced_segments
    )

    # 2. Plot extracted voiced audio
    voiced_audio = np.stack([left_voiced, right_voiced])

    time = np.arange(voiced_audio.shape[1]) / fs

    plt.figure(figsize=(14, 4))
    plt.plot(time, voiced_audio[0], label="Left")
    plt.plot(time, voiced_audio[1], label="Right", alpha=0.7)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Extracted voiced audio")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 3. Plot harmonic frequency mask
    plot_harmonic_frequency_mask(
        diagnostics["frequencies"],
        diagnostics["mean_power"],
        diagnostics["power_db"],
        diagnostics["valid_frequency_mask"]
    )

    print("\nDetected voiced segments:")
    for start, end in voiced_segments:
        print(f"{start:.3f} - {end:.3f} s")

    print("Extracted voiced audio shape:", voiced_audio.shape)
    print("Feature shape:", features.shape)

    # pre-processed signal
    plot_preprocessed_signals(
        diagnostics["left"],
        diagnostics["right"],
        diagnostics["left_voiced"],
        diagnostics["right_voiced"],
        fs
    )

    plot_voiced_signal(
        diagnostics["left"],
        fs,
        diagnostics["voiced_segments"]
    )

    frequencies = diagnostics['frequencies']
    inspect_features(features, frequencies)