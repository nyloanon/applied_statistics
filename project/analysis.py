import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import t as student_t
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
from scipy.stats import chi2 as chi2_dist
import pandas as pd

# chi squared

def _build_covariance(stat_sigma, sys_common=(), sys_independent=None):
    stat = np.asarray(stat_sigma, dtype=float)

    if stat.ndim != 1:
        raise ValueError("stat_sigma must be a 1D array.")
    if np.any(~np.isfinite(stat)) or np.any(stat < 0):
        raise ValueError("stat_sigma must contain finite, nonnegative values.")

    cov = np.diag(stat**2)

    if sys_independent is not None:
        sys_ind = np.asarray(sys_independent, dtype=float)
        if sys_ind.shape != stat.shape:
            raise ValueError("sys_independent must match stat_sigma in shape.")
        if np.any(~np.isfinite(sys_ind)) or np.any(sys_ind < 0):
            raise ValueError("sys_independent must be finite and nonnegative.")
        cov += np.diag(sys_ind**2)

    for source in sys_common:
        source = np.asarray(source, dtype=float)
        if source.shape != stat.shape:
            raise ValueError("Each sys_common source must match stat_sigma in shape.")
        if np.any(~np.isfinite(source)):
            raise ValueError("sys_common sources must be finite.")
        cov += np.outer(source, source)

    return cov


def chi2_test(values, model_values, stat_sigma, *,
              sys_common=(), sys_independent=None,
              n_fit_parameters=0):
    """Compare measurements with model values, including statistical and
    systematic covariance. Returns chi-square, degrees of freedom, and p-value.
    """
    y = np.asarray(values, dtype=float)
    model = np.asarray(model_values, dtype=float)

    if y.ndim != 1 or model.shape != y.shape:
        raise ValueError("values and model_values must be matching 1D arrays.")
    if np.any(~np.isfinite(y)) or np.any(~np.isfinite(model)):
        raise ValueError("values and model_values must be finite.")
    if not 0 <= n_fit_parameters < len(y):
        raise ValueError("n_fit_parameters must be between 0 and len(values)-1.")

    cov = _build_covariance(stat_sigma, sys_common, sys_independent)
    residual = y - model

    # Solve V z = residual; pinv handles a singular covariance if necessary.
    chi2_value = float(residual @ np.linalg.pinv(cov) @ residual)
    dof = len(y) - n_fit_parameters
    p_value = float(chi2_dist.sf(chi2_value, dof))

    return {
        "chi2": chi2_value,
        "dof": dof,
        "reduced_chi2": chi2_value / dof,
        "p_value": p_value,
        "covariance": cov,
    }


def chi2_against_weighted_mean(values, stat_sigma, *,
                               sys_common=(), sys_independent=None):
    """Fit a common mean by generalized least squares, then test its fit."""
    y = np.asarray(values, dtype=float)

    if y.ndim != 1 or len(y) < 2:
        raise ValueError("values must be a 1D array with at least two values.")

    cov = _build_covariance(stat_sigma, sys_common, sys_independent)
    cov_inv = np.linalg.pinv(cov)
    ones = np.ones(len(y))

    denominator = float(ones @ cov_inv @ ones)
    if denominator <= 0:
        raise ValueError("Uncertainties do not define a usable covariance matrix.")

    mean = float((ones @ cov_inv @ y) / denominator)

    result = chi2_test(
        y,
        np.full_like(y, mean),
        stat_sigma,
        sys_common=sys_common,
        sys_independent=sys_independent,
        n_fit_parameters=1,
    )
    result["mean"] = mean
    result["mean_uncertainty"] = float(np.sqrt(1.0 / denominator))
    return result


def add_p_value(result):
    dof = result["dof"]
    result["p_value"] = (
        float(chi2_dist.sf(result["chi2"], dof)) if dof > 0 else np.nan
    )
    return result

# g calculation
def g_pendulum(L: float, T: float, L_sys_std: float, T_sys_std: float, L_stat_std: float, T_stat_std: float)-> np.ndarray:
    g: float = L * (2.0 * np.pi / T) **2
    g_sys_std: float = np.sqrt(((2.0 * np.pi / T)**2 * L_sys_std)**2 + (-2.0 * L * (2.0 * np.pi)**2 / T**3 * T_sys_std)**2)
    g_stat_std: float = np.sqrt(((2.0 * np.pi / T)**2 * L_stat_std)**2 + (-2.0 * L * (2.0 * np.pi)**2 / T**3 * T_stat_std)**2)
    return np.asarray([g, g_sys_std, g_stat_std])

def g_incline(a, theta, d_ball, d_rail, delta_theta,
              stat_unc, sys_unc):
    """
    Angles must be in radians.

    stat_unc and sys_unc are dictionaries with keys:
      "a", "theta", "d_ball", "d_rail", "delta_theta"

    Each value is a 1-sigma uncertainty in the corresponding input.
    """
    phi = theta + delta_theta
    denominator = d_ball**2 - d_rail**2

    if np.isclose(denominator, 0.0):
        raise ValueError("d_ball**2 - d_rail**2 is too close to zero.")
    if np.isclose(np.sin(phi), 0.0):
        raise ValueError("sin(theta + delta_theta) is too close to zero.")

    factor = 1.0 + (2.0 / 5.0) * d_ball**2 / denominator
    g = a * factor / np.sin(phi)

    # Sensitivity of g to each input
    dg_da = factor / np.sin(phi)
    dg_dtheta = -a * factor * np.cos(phi) / np.sin(phi)**2
    dg_ddelta_theta = dg_dtheta

    dg_d_ball = (
        a / np.sin(phi)
        * (-(4.0 / 5.0) * d_ball * d_rail**2 / denominator**2)
    )
    dg_d_rail = (
        a / np.sin(phi)
        * ((4.0 / 5.0) * d_ball**2 * d_rail / denominator**2)
    )

    derivatives = {
        "a": dg_da,
        "theta": dg_dtheta,
        "d_ball": dg_d_ball,
        "d_rail": dg_d_rail,
        "delta_theta": dg_ddelta_theta,
    }

    sigma_stat = np.sqrt(sum(
        (derivatives[k] * stat_unc.get(k, 0.0))**2 for k in derivatives
    ))
    sigma_sys = np.sqrt(sum(
        (derivatives[k] * sys_unc.get(k, 0.0))**2 for k in derivatives
    ))

    return g, sigma_stat, sigma_sys

# linear function

def linear(t: np.ndarray, m: float)-> np.ndarray:
    return m * t

# measurements

# pendulum
length_measuring_tape_gaussian_bottom = np.array([0.36, 0.356, 0.357, 0.355]) # m
length_measuring_tape_gaussian_top = np.array([22.2315, 22.155, 22.160, 22.158])

length_laser_to_top = np.array([22.156, 22.154, 22.153, 22.150]) # m. To the cardboard
length_laser_to_bottom = np.array([0.362, 0.358, 0.359, 0.361]) # m. To the bottom of the pendulum


sig_length_measuring_tape_gaussian_bottom = np.array([0.02, 0.05, 0.01, 0.01]) # m
sig_length_measuring_tape_gaussian_top = np.array([0.13, 0.09, 0.10, 0.11]) # m. Height of pendulum: 36  mm

sig_length_laser_to_bottom = 0.001 * np.ones_like(length_laser_to_bottom) # m
sig_length_laser_to_top = 0.02 * np.ones_like(length_laser_to_top) # m

# Gaussian error propogation: statistical + systematic (independence between the measurements of top and bottom and single measurements)
# Lengths and per-measurement systematic uncertainties
tape_lengths = (
    length_measuring_tape_gaussian_top
    - length_measuring_tape_gaussian_bottom
)
tape_length_sys_errors = np.sqrt(
    sig_length_measuring_tape_gaussian_top**2
    + sig_length_measuring_tape_gaussian_bottom**2
)

laser_lengths = length_laser_to_top - length_laser_to_bottom
laser_length_sys_errors = np.sqrt(
    sig_length_laser_to_top**2
    + sig_length_laser_to_bottom**2
)

# Statistical uncertainty estimated from the spread across four people
tape_mean = np.mean(tape_lengths)
tape_sd = np.std(tape_lengths, ddof=1)
tape_stat_error = tape_sd / np.sqrt(len(tape_lengths))

laser_mean = np.mean(laser_lengths)
laser_sd = np.std(laser_lengths, ddof=1)
laser_stat_error = laser_sd / np.sqrt(len(laser_lengths))

# Assuming each person's systematic error is independent
tape_sys_error = np.sqrt(np.sum(tape_length_sys_errors**2)) / len(tape_lengths)
laser_sys_error = np.sqrt(np.sum(laser_length_sys_errors**2)) / len(laser_lengths)

# chi squared of length measurements

tape_result = chi2_test(
    values=tape_lengths,
    model_values=np.full_like(tape_lengths, tape_mean),
    stat_sigma=np.full_like(tape_lengths, tape_sd),
    sys_common=(tape_length_sys_errors,),
    n_fit_parameters=1,
)

laser_result = chi2_test(
    values=laser_lengths,
    model_values=np.full_like(laser_lengths, laser_mean),
    stat_sigma=np.full_like(laser_lengths, laser_sd),
    sys_common=(laser_length_sys_errors,),
    n_fit_parameters=1,
)

tape_result = add_p_value(tape_result)
laser_result = add_p_value(laser_result)

# Shared bins make the two distributions comparable
all_lengths = np.concatenate([tape_lengths, laser_lengths])
bin_width = 0.005
bins = np.arange(
    np.floor(all_lengths.min() / bin_width) * bin_width,
    np.ceil(all_lengths.max() / bin_width) * bin_width + bin_width,
    bin_width,
)

plt.hist(tape_lengths, bins=bins, alpha=0.6, label="Tape", edgecolor="black")
plt.hist(laser_lengths, bins=bins, alpha=0.6, label="Laser", edgecolor="black")

plt.xlabel("Pendulum length (m)")
plt.ylabel("Count")
plt.legend()
plt.tight_layout()
plt.savefig('length_measurements_hist.png')
plt.close()

# period measurements
data_dir = Path("data/pendelum_period")
measurements = {}

fig, (ax_time, ax_hist) = plt.subplots(1, 2, figsize=(13, 5))

for file_path in data_dir.glob("*.dat"):
    person, measurement_type = file_path.stem.split("_", maxsplit=1)

    data = np.loadtxt(file_path, usecols=(0, 1))
    times = data[:, 1]
    elapsed_times = times - times[0]
    period_numbers = np.arange(len(times))

    intervals = np.diff(times)
    period = np.mean(intervals)
    period_error = (
        np.std(intervals, ddof=1) / np.sqrt(len(intervals))
        if len(intervals) > 1 else float("nan")
    )

    measurements[(person, measurement_type)] = {
        "times": elapsed_times,
        "period_numbers": period_numbers,
        "period": period,
        "error": period_error,
    }

    label = f"{person} — {measurement_type}"
    ax_time.scatter(period_numbers, elapsed_times, s=20, label=label)

    if np.isfinite(period_error):
        center = linear(period_numbers, period)
        band = period_numbers * period_error
        ax_time.fill_between(
            period_numbers, center - band, center + band, alpha=0.15
        )

# Weighted mean across files with finite, nonzero uncertainties
valid = [
    result for result in measurements.values()
    if np.isfinite(result["error"]) and result["error"] > 0
]

period_weights = np.array([1 / result["error"]**2 for result in valid])
file_periods = np.array([result["period"] for result in valid])
file_errors = np.array([result["error"] for result in valid])

period_weights = 1 / file_errors**2
period_weighted_mean = np.sum(period_weights * file_periods) / np.sum(period_weights)
period_stat_error = np.sqrt(1 / np.sum(period_weights))
period_sys_error = 0.01

period_result = chi2_test(
    values=file_periods,
    model_values=np.full_like(file_periods, period_weighted_mean),
    stat_sigma=file_errors,
    sys_common=(np.full_like(file_errors, period_sys_error),),
    n_fit_parameters=1,
)



# Mean-period line on the time-series plot
max_period_number = max(
    result["period_numbers"][-1] for result in measurements.values()
)
line_x = np.linspace(0, max_period_number, 300)
ax_time.plot(
    line_x,
    linear(line_x, period_weighted_mean),
    color="black",
    linewidth=2,
    label=f"Weighted mean = {period_weighted_mean:.5f} ± {period_stat_error:.5f} s",
)
ax_time.set_xlabel("Period number")
ax_time.set_ylabel("Elapsed time (s)")
ax_time.legend(fontsize="small")
ax_time.grid(True, alpha=0.3)

# Histogram of the period estimates
period_values = np.array([result["period"] for result in measurements.values()])
bin_width = 0.005
bins = np.arange(
    np.floor(period_values.min() / bin_width) * bin_width,
    np.ceil(period_values.max() / bin_width) * bin_width + bin_width,
    bin_width,
)
ax_hist.hist(period_values, bins=bins, edgecolor="black")
ax_hist.axvline(
    period_weighted_mean,
    color="red",
    linestyle="--",
    label=f"Weighted mean = {period_weighted_mean:.5f} s",
)
ax_hist.set_xlabel("Period (s)")
ax_hist.set_ylabel("Count")
ax_hist.set_title("Distribution of period estimates")
ax_hist.legend()
ax_hist.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
plt.savefig('periods_hist_and_plot.png')
plt.close()

print(
    'Results for chi squared and p_values for period and length measurements:\n'
    f'length measurements: \n tape: chi2 = {tape_result["chi2"]} , p_value = {tape_result["p_value"]} for {tape_result['dof']} dof \n laser: chi2 = {laser_result['chi2']}, p_value = {laser_result['p_value']} for {laser_result['dof']} dof.\n'
    f'period measurements: \n chi2 = {period_result['chi2']}, p_value = {period_result['p_value']} for {period_result['dof']} dof.\n'
)

# calculation of g and deviation from local value
g_lit: float = 9.81584  # Copenhagen

# gaussian errors for length measurement and period
g_tape_gaussian: np.ndarray = g_pendulum(tape_mean, period_weighted_mean, tape_sys_error, period_sys_error, tape_stat_error, period_stat_error)
g_laser_gaussian: np.ndarray = g_pendulum(laser_mean, period_weighted_mean, laser_sys_error, period_sys_error, laser_stat_error, period_stat_error)

print(
    'Pendulum reults for gravitational acceleration:\n'
    rf'Tape measurements, g_tape_gaussian = ({g_tape_gaussian[0]} $\pm$ sys = {g_tape_gaussian[1]} $\pm$ stat = {g_tape_gaussian[2]}) $m/s^2$ \n'
    rf'Laser measurements, g_laser_gaussian = ({g_laser_gaussian[0]} $\pm$ sys = {g_laser_gaussian[1]} $\pm$ stat = {g_tape_gaussian[2]}) $m/s^2$ \n'
    f'Assuming gaussian errors, the deviation from the literature value is:\nz_laser = {abs(g_lit - g_laser_gaussian[0]) / np.sqrt(g_laser_gaussian[1] ** 2 + g_laser_gaussian[2] ** 2)} and z_tape = {abs(g_lit - g_tape_gaussian[0]) / np.sqrt(g_tape_gaussian[1] ** 2 + g_tape_gaussian[2] ** 2)}\n'
)

# incline

# read waveform data
def read_waveform(path):
    # Skips the # metadata and reads the column-name row as the CSV header
    df = pd.read_csv(path, comment="#")
    df.columns = df.columns.str.strip()
    return df


def position_model(t, x0, v0, a):
    return x0 + v0 * t + 0.5 * a * t**2

def fit_acceleration_one_run(times, position_repeats,
                             scale_fractional_uncertainty=0.0):
    """
    times: one run's elapsed times, shape (n_gates,)
    position_repeats: repeated readings of those same gate positions,
                      shape (n_repeats, n_gates), in metres
    scale_fractional_uncertainty: fractional tape-scale uncertainty
    """
    times = np.asarray(times, dtype=float)
    position_repeats = np.asarray(position_repeats, dtype=float)

    if position_repeats.ndim != 2:
        raise ValueError("position_repeats must have shape (n_repeats, n_gates).")
    if position_repeats.shape[1] != len(times):
        raise ValueError("There must be one position column per time/gate.")

    x_mean = position_repeats.mean(axis=0)
    x_se = position_repeats.std(axis=0, ddof=1) / np.sqrt(position_repeats.shape[0])

    # A zero observed SE is not proof of zero uncertainty. Exclude such
    # points rather than assigning them infinite weight.
    use = x_se > 0
    if use.sum() <= 3:
        raise ValueError(
            "Need more than 3 gates with nonzero estimated SE for this weighted fit. "
            "Use a justified nonzero uncertainty for zero-spread readings, or "
            "report that the statistical fit uncertainty cannot be estimated."
        )

    t_fit = times[use] - times[0]
    params, covariance = curve_fit(
        position_model,
        t_fit,
        x_mean[use],
        sigma=x_se[use],
        absolute_sigma=True,
    )

    a = float(params[2])
    a_stat_se = float(np.sqrt(covariance[2, 2]))
    dof = int(use.sum() - len(params))
    a_stat_95 = float(student_t.ppf(0.975, dof) * a_stat_se)

    # A common position offset has no effect on a. A tape scale error does.
    a_sys_scale = abs(a) * float(scale_fractional_uncertainty)

    return {
        "a": a,
        "a_stat_se": a_stat_se,
        "a_stat_95ci_halfwidth": a_stat_95,
        "a_sys_scale": a_sys_scale,
        "params": params,
        "used_gates": use
    }

def delta_theta(theta1, theta2, sig_sys_theta1, sig_sys_theta2):
    theta1 = np.asarray(theta1, dtype=float)
    theta2 = np.asarray(theta2, dtype=float)

    if theta1.shape != theta2.shape:
        raise ValueError("theta1 and theta2 must have the same shape.")

    differences = theta1 - theta2
    averages = (theta1 + theta2) / 2

    delta = np.mean(differences)
    theta = np.mean(averages)

    n = differences.size
    if n > 1:
        sig_stat_delta = np.std(differences, ddof=1) / np.sqrt(n)
        sig_stat_theta = np.std(averages, ddof=1) / np.sqrt(n)
    else:
        sig_stat_delta = np.nan
        sig_stat_theta = np.nan

    # Assumes the two systematic uncertainties are independent.
    sig_sys_delta = np.sqrt(sig_sys_theta1**2 + sig_sys_theta2**2)
    sig_sys_theta = 0.5 * sig_sys_delta

    delta_params = np.array([delta, sig_stat_delta, sig_sys_delta])
    theta_params = np.array([theta, sig_stat_theta, sig_sys_theta])

    return delta_params, theta_params

# measurements
ball_diameter_1 = np.array([11.9, 12.1, 12.2, 12.0]) * 1.0e-3 # mm. Error = 0.1 mm (caliper)
ball_diameter_2 = np.array([16.0, 15.7, 15.9, 15.8]) * 1.0e-3 # mm. Error = 0.1 mm (caliper)

rail_width = np.array([6.1, 5.5, 6.0, 5.5]) * 1.0e-3 # mm. Error = 0.1 mm (caliper)

gate_positions = np.array([[23.8, 37.0, 50.1, 63.1, 75.9], [23.8, 36.9, 49.9, 62.9, 75.8], [23.8, 36.9, 50.0, 62.8, 75.9], [23.8, 36.8, 49.9, 62.9, 75.7]]) * 1.0e-2 # In cm. Error: 0.1 cm

sig_sys_gate_position = np.full(gate_positions.shape[1], 0.1e-2)  # 0.1 cm = 0.001 m

angle_hanging_1 = np.array([14.10, 14.05, 14.31, 14.07]) # degrees
angle_hanging_2 = np.array([13.95, 14.15, 14.10, 13.96]) # degrees

sig_angle_hanging_1 = np.array([0.3, 0.1, 0.2, 0.2]) # degrees
sig_angle_hanging_2 = np.array([0.2, 0.1, 0.2, 0.1]) # degrees

length = np.array([88.70, 88.68, 88.71, 88.65]) * 1.0e-2 # cm. Error = 0.1 cm (tape)
height = np.array([22.25, 22.15, 22.26, 22.21]) * 1.0e-2 # cm.  Error = 0.1 cm (tape)

sig_tape = 0.1 * 1.0e-2 # cm
sig_caliper = 0.1 * 1.0e-3 # mm

# computations
pre: str = 'time_series_'
files: np.ndarray = np.asarray([pre + '1_large', pre + '2_large', pre + '1_small', pre + '2_small']) 

# Adjust these after inspecting the waveform.
sample_rate = 1000  # Hz, from the file metadata
min_peak_spacing_s = 0.05
min_distance_samples = int(min_peak_spacing_s * sample_rate)

peak_times_collection: dict = {}
acceleration_collection: dict = {}

for file in files:
    df = read_waveform(Path(f"data/{file}.csv"))
    time = df["Time (s)"].to_numpy()
    voltage = df["Channel 1 (V)"].to_numpy()


    peak_indices, properties = find_peaks(
        voltage,
        prominence=0.1,                 # voltage units; tune to pulse size
        distance=min_distance_samples,
    )

    peak_times = time[peak_indices]
    peak_times_collection[file] = peak_times
    print(f"For file {file}, detected peak times (s):", peak_times)

    if len(peak_times) >= 2:
        first_interval = peak_times[1] - peak_times[0]
        print(f"First peak-to-peak interval: {first_interval:.6f} s")
    else:
        print("Fewer than two peaks detected; adjust prominence/distance.")

    plt.plot(time, voltage, label="Waveform")
    plt.plot(peak_times, voltage[peak_indices], "x", label="Detected peaks")
    plt.xlabel("Time (s)")
    plt.ylabel("Voltage (V)")
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{file}.png')
    plt.close()
 
    acc_fit_params = fit_acceleration_one_run(peak_times_collection[file], gate_positions)
    acceleration_collection[file] = acc_fit_params


for ball_size in ("large", "small"):
    for orientation in ("1", "2"):
        key = f"{pre}{orientation}_{ball_size}"
        fit = acceleration_collection[key]
        print(
            f"Orientation {orientation}, {ball_size} ball: "
            f"a = {fit['a']:.4f} ± {fit['a_stat_se']:.4f} m/s² (stat. SE)"
        )


def mean_and_se(values):
    values = np.asarray(values, dtype=float)
    return values.mean(), values.std(ddof=1) / np.sqrt(values.size)

def mean_independent_uncertainty(sigmas):
    """Uncertainty of a mean, if each reading's uncertainty is independent."""
    sigmas = np.asarray(sigmas, dtype=float)
    return np.sqrt(np.sum(sigmas**2)) / sigmas.size


# Means and statistical standard errors for ball diameters
db_large, db_large_stat = mean_and_se(ball_diameter_2)
db_small, db_small_stat = mean_and_se(ball_diameter_1)

# Rail-width mean and statistical standard error
dr_mean, dr_stat = mean_and_se(rail_width)

# Mean angle and statistical standard error, in radians
theta1_deg, theta1_stat_deg = mean_and_se(angle_hanging_1)
theta2_deg, theta2_stat_deg = mean_and_se(angle_hanging_2)

theta_by_orientation = {
    "1": np.deg2rad(theta1_deg),
    "2": np.deg2rad(theta2_deg),
}
theta_stat_by_orientation = {
    "1": np.deg2rad(theta1_stat_deg),
    "2": np.deg2rad(theta2_stat_deg),
}

# Treat the supplied angle uncertainties as independent reading-level
# instrument uncertainties. Convert the uncertainty of each mean to radians.
theta1_sys_deg = mean_independent_uncertainty(sig_angle_hanging_1)
theta2_sys_deg = mean_independent_uncertainty(sig_angle_hanging_2)

theta_sys_by_orientation = {
    "1": np.deg2rad(theta1_sys_deg),
    "2": np.deg2rad(theta2_sys_deg),
}

# Systematic uncertainty for the mean diameters/rail width:
# assumes the caliper's stated accuracy applies to each reported mean.
# If it is a shared calibration uncertainty, don't divide it by sqrt(n).
db_sys = sig_caliper
dr_sys = sig_caliper

ball_by_size = {
    "large": (db_large, db_large_stat, db_sys),
    "small": (db_small, db_small_stat, db_sys),
}

g_results = {}

for file, fit in acceleration_collection.items():
    _, _, orientation, ball_size = file.split("_")

    a = fit["a"]
    a_stat = fit["a_stat_se"]
    a_sys = fit["a_sys_scale"]  # Nonzero only if scale uncertainty was supplied

    d_ball, d_ball_stat, d_ball_sys = ball_by_size[ball_size]

    stat_unc = {
        "a": a_stat,
        "theta": theta_stat_by_orientation[orientation],
        "d_ball": d_ball_stat,
        "d_rail": dr_stat,
        "delta_theta": 0.0,
    }

    sys_unc = {
        "a": a_sys,
        "theta": theta_sys_by_orientation[orientation],
        "d_ball": d_ball_sys,
        "d_rail": dr_sys,
        "delta_theta": 0.0,
    }

    g, g_stat, g_sys = g_incline(
        a=a,
        theta=theta_by_orientation[orientation],
        d_ball=d_ball,
        d_rail=dr_mean,
        delta_theta=0.0,
        stat_unc=stat_unc,
        sys_unc=sys_unc,
    )

    g_results[file] = {
        "g": g,
        "g_stat": g_stat,
        "g_sys": g_sys,
    }

    print(
        f"{file}: g = {g:.4f} ± {g_stat:.4f} (stat) "
        f"± {g_sys:.4f} (sys) m/s²"
    )