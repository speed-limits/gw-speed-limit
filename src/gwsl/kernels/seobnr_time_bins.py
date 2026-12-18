"""What the time-binned SEOBNRv5PHM likelihood (likelihood/seobnr_time_bins.cuh) is made from, of one waveform of the
event.

The fiducial is one physical point. Its orbit, the model's equations at points of it and its waveform come from
`fiducial(point, f_min, kind, values)` (EOB.fiducial: the full kernels). Here: the bins in radius, the edges in time
and the fiducial's carrier and values at them, once for an event. The tables of the sums over the band are made on
the device from these (likelihood/seobnr_bin_tables.cuh).
"""

import itertools

import numpy as np
from scipy.interpolate import CubicSpline

from .seobnr_tables import N_NODES, STRAIN_SCALE, edge_filter, header_size

C_LIGHT = 299792458.0
MTSUN = 4.925490947641267e-06  # a solar mass [s]
SPIN_RHO_END = 2.0137527074704766  # where the table of the spins ends (kSpinRhoEnd)
EDGE_WORDS, LIST_WORDS, HEAD = 32, 22, 26  # kEdgeWords, kListWords, the header of the doubles
DATA_MOMENTS, POWER_MOMENTS = 4, 7  # powers of the place of a bin in its interval of the calibration spline
NODE_PAIRS = N_NODES * (N_NODES + 1) // 2
SPLIT_WIDTH, PRODUCT_ROWS, SPLIT_ROWS = 112, 128, 64  # kSplitWidth, kProductRows, kSplitRows
CARRIER_OVER = 8  # points a sample of the table of the carrier's phase (kCarrierOver)
MODE_TIMES = 64  # times of the modes at most (kModeTimesMost)


def grid(samples):
    """The samples around the arrival sample where a bin function can be (TimeBins::grid_first, grid_count): back
    past the start of the segment, and 400 after it."""
    return np.arange(-(samples + 8), 400)


def event_arrays(tables):
    """The data, weights and calibration bands of an event as the sums read them (tables: seobnr_tables.prepare)."""
    fd = tables["fd"]
    nd, nf = len(tables["geometry"]), len(fd.f)
    doubles = tables["doubles"]
    h = header_size(nd)
    data = doubles[h : h + 2 * nd * nf].reshape(nd, nf, 2)
    weights = doubles[h + 2 * nd * nf : h + 3 * nd * nf].reshape(nd, nf)
    # of each detector: the place of a bin in its interval of the detector's nodes, and the bins of each interval
    place = doubles[h + 3 * nd * nf : h + 7 * nd * nf].reshape(nd, nf, 4)[..., 1]
    head = doubles[:h]
    f_wave, dt = head[4], head[5]
    samples = round(1.0 / (dt * fd.df))
    first = head[8 + 13 * nd + N_NODES**2 + 2 * nd * N_NODES :][: nd * N_NODES].astype(int).reshape(nd, N_NODES)
    return {
        "f": np.asarray(fd.f), "bins": np.rint(np.asarray(fd.f) / fd.df).astype(int), "dt": dt, "f_wave": f_wave,
        "data_weight": (data[..., 0] + 1j * data[..., 1]) * weights / STRAIN_SCALE, "weight": weights / STRAIN_SCALE**2,
        "response": edge_filter(f_wave, dt, samples)[0](fd.f), "place": place, "geometry": tables["geometry"],
        "bands": [[slice(a, b) for a, b in itertools.pairwise(np.r_[own[: N_NODES - 1], nf])] for own in first],
        "gmst0": head[0], "gmst_rate": head[1], "samples": samples, "f_ref": head[3],
        "trigger": head[2], "nodes": head[8 + 13 * nd :][: N_NODES**2].reshape(N_NODES, N_NODES),
    }


def node_maps(E):
    """The sums of a band at the nodes of the calibration, from its moments (the sums with the powers of the place
    of a bin in each interval of the spline): the map of the DATA_MOMENTS of each interval to the nodes
    [intervals * DATA_MOMENTS, nodes], and that of the POWER_MOMENTS to the pairs of nodes k <= l (row-major)
    [intervals * POWER_MOMENTS, pairs]. A function of a node is a cubic of the place in each interval
    (seobnr_marginal_gpu.cuh: spline_map and kSplinePower)."""
    C, eye = E["nodes"], np.eye(N_NODES)
    local = np.stack([eye[:-1], eye[1:], C[:-1], C[1:]], axis=-1)  # [interval, node, spline function]
    cubic = np.array([[1, -1, 0, 0], [0, 1, 0, 0], [0, -1 / 3, 0.5, -1 / 6], [0, -1 / 6, 0, 1 / 6]])
    coef = local @ cubic  # [interval, node, power]
    # the functions of the nodes add up to one at every frequency: the sum over the nodes is the whole band
    if not np.allclose(coef.sum(axis=1), [1.0, 0.0, 0.0, 0.0], atol=1e-9):
        raise ValueError("the calibration spline does not keep a constant")
    data = coef.transpose(0, 2, 1).reshape(-1, N_NODES)
    pairs = np.zeros((N_NODES - 1, POWER_MOMENTS, NODE_PAIRS))
    at = 0
    for k in range(N_NODES):
        for l in range(k, N_NODES):
            for p in range(DATA_MOMENTS):
                pairs[:, p : p + DATA_MOMENTS, at] += coef[:, k, p : p + 1] * coef[:, l, :]
            at += 1
    return data, pairs.reshape(-1, NODE_PAIRS)


def antenna(E, ra, dec, psi, t_c):
    """F_plus - i F_cross of each detector and the arrival of a signal there [s from the start of the segment]."""
    gmst = E["gmst0"] + E["gmst_rate"] * t_c
    phi, theta = ra - gmst, 0.5 * np.pi - dec
    sp, cp, st, ct, sq, cq = np.sin(phi), np.cos(phi), np.sin(theta), np.cos(theta), np.sin(psi), np.cos(psi)
    u, v = np.array([cp * ct, ct * sp, -st]), np.array([-sp, cp, 0.0])
    m, n = -u * sq - v * cq, -u * cq + v * sq
    F, arrival = [], []
    for g in E["geometry"]:
        T = g[:9].reshape(3, 3)
        F.append((m @ T @ m - n @ T @ n) - 1j * (m @ T @ n + n @ T @ m))
        arrival.append(E["trigger"] + t_c - np.array([st * cp, st * sp, ct]) @ g[9:12] / C_LIGHT)
    return np.array(F), np.array(arrival)


def time_edges(first, single=(-8, 16), growth=0.3, cap=400.0, step=2.0, to=40.0, tail=1.18, last=399.0):
    """Edges [samples]: at or before the arrival sample (ending at 0), and after it (from 1). One sample apart
    inside `single`; before, steps of `growth` of the time to the attachment, `cap` at most; after, `step` to `to`,
    then growing."""
    t = [0.0]
    while t[-1] > first:
        t.append(max(first, t[-1] - (1.0 if single[0] < t[-1] <= 0 else min(cap, max(step, growth * abs(t[-1]))))))
    left, t, s = np.array(t[::-1]), [1.0], step
    while t[-1] < to:
        t.append(t[-1] + (1.0 if t[-1] < single[1] else step))
    while t[-1] < last:
        s *= tail
        t.append(min(last, t[-1] + s))
    return left, np.array(t)


def radial_tables(fiducial, point, f_wave, lightest=0.6, *, step=0.25, r_mid=6.0, ratio=1.1, knot=0.0264):
    """The bins in radius: the edges, the fiducial's orbit at them and at a list of radii, and the frequency at
    10 M. The fiducial's orbit starts lower than the event's waveform, so that it reaches past the start of a row
    with `lightest` of its total mass (0.6 at most). Only its orbit is read: its waveform from there may be longer
    than the segment holds. knot: the step in ln r of the list, whose radii are points of the orbit of every row:
    every kernel after the orbit walks them. 0.0264 keeps what 0.0132 kept on four events, to 0.001% of the
    effective sample size, for 6% less time a call; 0.06 loses 0.01 to 0.02%."""
    for part in np.geomspace(min(lightest, 0.6), 1.0, 8):
        head = fiducial(point, part * f_wave, 3, None)[0]
        if head[13] > 0 and head[12] in (0.0, 2.0):  # it has an orbit (2: and a waveform too long for the segment)
            break
    else:
        raise ValueError("the fiducial has no orbit")
    f_low, t_attach, t_end = part * f_wave, head[0], head[1]
    coarse = fiducial(point, f_low, 0, np.linspace(0.0, t_end, 16001))
    r_start, r_end = coarse[0, 1], coarse[-1, 1]
    want = np.geomspace(r_end * 1.0002, r_start * 0.9998, 1600)
    orbit = fiducial(point, f_low, 0, np.interp(want, coarse[::-1, 1], coarse[::-1, 0]))
    orbit = orbit[np.argsort(orbit[:, 1])]
    orbit = orbit[np.r_[True, np.diff(orbit[:, 1]) > 0]]
    phase_attach = fiducial(point, f_low, 0, np.array([t_attach]))[0, 2]
    # time, phase, prst, pphi, omega, H, omega_circ, chi1, chi2 as functions of ln r
    columns = np.column_stack([orbit[:, 0] - t_attach, orbit[:, 2] - phase_attach, orbit[:, 3], orbit[:, 4],
                               orbit[:, 6], orbit[:, 5], orbit[:, 7], orbit[:, 8], orbit[:, 9]])
    F = CubicSpline(np.log(orbit[:, 1]), columns)
    r_out, r_mid = 0.999 * orbit[-1, 1], max(r_mid, 1.05 * r_end)
    edges = np.r_[np.arange(r_mid - step, r_end * 1.01, -step)[::-1],
                  np.geomspace(r_mid, r_out, int(np.ceil(np.log(r_out / r_mid) / np.log(ratio))) + 1)]
    K, x = len(edges), np.log(edges)
    v, slope = F(x), F(x, 1) / edges[:, None]
    base = np.column_stack([edges, v[:, 2], v[:, 3], v[:, 4], np.zeros(K)])
    size = 1e-5 * np.maximum(np.abs(v[:, 2:4]), 1e-7)
    points = [base]
    for b in range(2):
        for sign in (1.0, -1.0):
            moved = base.copy()
            moved[:, 1 + b] += sign * size[:, b]
            points.append(moved)
    at = fiducial(point, f_low, 1, np.concatenate(points)).reshape(5, K, 11)
    table = np.zeros((K, EDGE_WORDS))
    table[:, 0], table[:, 1] = edges, x
    table[:, 2:4], table[:, 4:6], table[:, 6:8] = v[:, 2:4], slope[:, 2:4], slope[:, 0:2]
    table[:, 8] = at[0, :, 2]
    for b in range(2):  # the change of the two slopes with momentum b
        table[:, [9 + b, 11 + b]] = (at[1 + 2 * b, :, :2] - at[2 + 2 * b, :, :2]) / (2 * size[:, b : b + 1])
    table[:, 13:15], table[:, 15:17] = slope[:, 2:4] - at[0, :, 0:2], slope[:, 0:2] - at[0, :, 2:4]
    table[:, 17:22], table[:, 22:27], table[:, 27:29] = v[:, 4:9] - at[0, :, 4:9], v[:, 4:9], v[:, 0:2]
    radii = np.exp(np.arange(np.log(r_out), np.log(r_end * 1.01), -knot))
    listed = np.zeros((len(radii), LIST_WORDS))
    listed[:, 0], listed[:, 1] = np.log(radii), radii
    listed[:, 2] = np.clip(np.searchsorted(edges, radii, side="right") - 1, 0, K - 2)
    listed[:, 3:12], listed[:, 12:21] = F(np.log(radii)), F(np.log(radii), 1)
    return table, listed, float(F(np.log(min(10.0, r_out)))[4])


def carrier_phases(fiducial, point, f_wave, samples, over=CARRIER_OVER, floor=1e-3):
    """The phase of each harmonic of the fiducial as a function of the sample from its attachment (over the grid of
    a segment of `samples`): before it the second harmonic's times j / 2, after it each harmonic's own while it
    lasts, then a constant rate."""
    span = grid(samples)
    fine = np.arange(span[0] * over, span[-1] * over + 1) / over
    for f_min in (min(9.0, f_wave), 0.6 * f_wave, 0.8 * f_wave, f_wave):
        if fiducial(point, f_min, 3, None)[0, 12] == 0:
            break
    y = fiducial(point, f_min, 2, fine).reshape(-1, 8, 2)
    y = y[..., 0] + 1j * y[..., 1]
    a = y[:, :4] if np.abs(y[:, 1]).sum() >= np.abs(y[:, 5]).sum() else y[:, 4:].conj()
    amp, zero = np.abs(a), int(np.flatnonzero(fine == 0)[0])
    peak = amp[:, 1].max()
    live = np.flatnonzero(amp[:, 1] > 1e-4 * peak)
    first, last = live[0], live[-1]
    second = np.empty(len(fine))
    second[first : last + 1] = np.unwrap(np.angle(a[first : last + 1, 1]))
    second[:first] = second[first] - (second[first + over] - second[first]) / over * np.arange(first, 0, -1)
    theta = np.empty((4, len(fine)))
    for j in range(4):
        theta[j, : zero + 1] = (j + 1) / 2 * second[: zero + 1]
        own = amp[zero + 1 : last + 1, j] > floor * peak
        n_own = len(own) if own.all() else int(np.argmin(own))
        if n_own > 4 * over:
            after = np.unwrap(np.angle(a[zero + 1 : zero + 1 + n_own, j]))
            theta[j, zero + 1 : zero + 1 + n_own] = 2 * theta[j, zero] - theta[j, zero - 1] + after - after[0]
            end = zero + n_own
        else:
            theta[j, zero + 1 : last + 1] = (j + 1) / 2 * second[zero + 1 : last + 1]
            end = last
        theta[j, end + 1 :] = theta[j, end] + (theta[j, end] - theta[j, end - over]) / over * np.arange(1, len(fine) - end)
    return fine, theta


def member_stretch(m1, m2, point, member_power):
    """How much the carrier of a binary is stretched in time (row_domain of the kernels): its total mass over the
    fiducial's, times the ratio of their symmetric mass ratios to member_power. Power 0 follows the total mass,
    which is right at the merger; 0.6 follows the chirp mass, which is right through a long inspiral."""
    nu = lambda a, b: a * b / (a + b) ** 2
    return (m1 + m2) / (point[0] + point[1]) * (nu(m1, m2) / nu(point[0], point[1])) ** member_power


def mode_times(reach, angle=None, turn=None, most=MODE_TIMES):
    """Times of the modes, in samples from the attachment (0, then earlier): sixteen from 1 to 6500 samples at a
    fixed ratio, then more at that ratio out to `reach`. angle(t) is the precession angle left at t samples before
    the attachment; with it, times are added so that no two are more than `turn` radians of it apart (the
    envelopes of the modes turn with the precession and are splines through these times). At most `most` times:
    `turn` is raised until they fit."""
    further = min(int(np.ceil(np.log(reach / 6500.0) / np.log(6500.0) * 15)), most - 17) if reach > 7000.0 else 0
    base = np.r_[np.geomspace(1.0, 6500.0, 16), np.geomspace(6500.0, reach, further + 1)[1:]]
    if angle is None or turn is None:
        return -np.r_[0.0, base]
    at = angle(base)
    while True:
        parts = np.maximum(1, np.ceil(np.diff(at) / turn)).astype(int)
        if parts.sum() + 2 <= most:
            break
        turn *= 1.1
    times = [base[0]]
    for lo, hi, n in zip(base[:-1], base[1:], parts):
        if n > 1:
            fine = np.geomspace(lo, hi, 513)
            a = angle(fine)
            rising = np.r_[True, np.diff(a) > 0.0]  # (the angle stays where the waveform has not started)
            times.extend(np.interp(np.linspace(a[0], a[-1], n + 1)[1:-1], a[rising], fine[rising]))
        times.append(hi)
    return -np.r_[0.0, times]


def precession_angle(theta, span, sample, point, over=CARRIER_OVER):
    """angle(t) for mode_times, from the fiducial: 5 (1 + 3 q / 4) / (96 omega), the leading post-Newtonian
    precession angle left at orbital frequency omega [1 / M]. theta: the phase of the second harmonic, `over`
    points a sample from span[0] (carrier_phases); sample: one sample in M."""
    q = min(point[0], point[1]) / max(point[0], point[1])

    def angle(t):
        place = np.clip(((-np.asarray(t, float) - span[0]) * over).astype(int), 1, len(theta) - 2)
        omega = (theta[place + 1] - theta[place - 1]) * over / 4.0 / sample  # the orbit's: half the harmonic's
        return 5.0 * (1.0 + 0.75 * q) / (96.0 * np.abs(omega))

    return angle


def spin_steps_of(total_mass, f_ref, least=(12, 16), most=(48, 64), step=1.3):
    """Steps of the spin table each way from the reference frequency, for rows as light as total_mass [solar
    masses]. `least` is enough while a step towards the merger is under `step` in rho = (M omega)^(-2/3). A
    lighter binary starts further out, so it gets more steps in proportion, up to `most`."""
    rho = (np.pi * f_ref * total_mass * MTSUN) ** (-2.0 / 3.0)
    more = max(1.0, (rho - SPIN_RHO_END) / (least[0] * step))
    return tuple(int(min(top, np.ceil(low * more))) for low, top in zip(least, most))


def member_range(bounds, point, ratio, member_power):
    """The members (first, ratio, count) that hold every row of a prior: from the smallest stretch (member_stretch)
    to the largest. The stretch is monotonic in the mass ratio at a chirp mass, so they are at these corners."""
    corners = []
    for chirp in bounds.M_c:
        for q in (1.0, bounds.q_min):
            total = chirp * (1.0 + q) ** 1.2 / q**0.6
            corners.append(member_stretch(total / (1.0 + q), total * q / (1.0 + q), point, member_power))
    first = int(np.floor(np.log(min(corners)) / np.log(ratio)))
    last = int(np.ceil(np.log(max(corners)) / np.log(ratio)))
    return ratio**first, ratio, last - first + 1


def prior_span(tables, point, fiducial, ratio=1.03):
    """Tables that hold every row of the prior of an event around a fiducial point: for each detector the first and
    last arrival sample, the samples from the start of the longest waveform to its attachment, and the lightest
    total mass over the fiducial's (a step of `ratio` under it). The longest: the model's own at the smallest
    chirp mass, for equal masses and for the most unequal, with the largest spins along the axis of the orbit that
    it has a waveform for in the segment (the whole grid if it has none)."""
    bounds, E = tables["bounds"], event_arrays(tables)
    longest = 0.0
    for q in (1.0, bounds.q_min):
        total = bounds.M_c[0] * (1.0 + q) ** 1.2 / q**0.6
        for spin in bounds.a_max * np.array([1.0, 0.9, 0.7, 0.4, 0.0]):
            corner = np.array(point, float)
            corner[:8] = [total / (1.0 + q), total * q / (1.0 + q), 0.0, 0.0, spin, 0.0, 0.0, spin]
            head = fiducial(corner, E["f_wave"], 3, None)[0]
            if head[12] == 0:
                longest = max(longest, head[0] / head[2])
                break
            longest = float(-grid(E["samples"])[0])  # a waveform of the prior is longer than the segment holds
    lightest = 2.0**1.2 * bounds.M_c[0] / (point[0] + point[1])  # equal masses
    lightest = ratio ** int(np.floor(np.log(lightest) / np.log(ratio))) / ratio
    arrivals = []
    for g in E["geometry"]:
        reach = np.linalg.norm(g[9:12]) / C_LIGHT  # of the detector from the centre of the Earth [s]
        arrivals.append((int(np.floor((E["trigger"] + bounds.t_c[0] - reach) / E["dt"])),
                         int(np.floor((E["trigger"] + bounds.t_c[1] + reach) / E["dt"]))))
    return arrivals, longest, lightest


def float_count(members, detectors, edges, offsets, arrivals):
    """The floats of the tables that the device makes of these inputs (gwsl_cuda_eob_bin_tables), and where each
    table starts: the carriers, the pairs, the splits, the second harmonic's whole products with the data, the
    products with the data at the nodes."""
    padded = (2 * edges + 15) // 16 * 16
    sizes = [(members * 4 * edges * 2 + 3) // 4 * 4, members * detectors * 2 * 10 * padded * padded,
             members * offsets * detectors * 10 * padded * SPLIT_WIDTH, 2 * members * detectors * arrivals * padded,
             2 * members * detectors * arrivals * 4 * padded * N_NODES]
    return np.r_[0, np.cumsum(sizes)]


def time_bins(fiducial, tables, point, arrival_samples=None, stretches=None, *, offsets=4, spin_steps=None,
              inside=1.2, pace=0.15, beyond=3.0, settled=1e-2, options=0, radial_ratio=1.1, member_power=0.0,
              member_ratio=1.06, lightest=None, mode_turn=1.0, log=None):
    """The doubles of the time bins of an event (EOB.with_time_bins): a header, the bins in radius, the times, and
    what the device makes the tables of the sums from.

    point: the fiducial, 14 physical values as EOB.log_likelihood takes them. arrival_samples: for each detector
    the first and last arrival sample to tabulate. stretches: (first, ratio, count) of the members: member m has
    the carrier stretched by first * ratio**m. Without the two: every row of the prior (prior_span, member_range).
    member_power: which member a row is on (member_stretch; seobnr_edges.tightest_mass_power has it for the rows
    of a posterior); member_ratio: of the stretches of two members (1.06 keeps what 1.03 kept on six events, between
    0.08% less and 0.4% more of the effective sample size, with half the tables to make; a seventh, with three
    detectors, kept 98.05% where 1.03 kept 98.92%). spin_steps: of
    the table of the spins each way (without them spin_steps_of). mode_turn: the most that the orbit's plane may
    precess between two times of the modes [rad] (mode_times). 1.0 leaves the times of a signal of 8 s as they
    were and keeps 99.6% of two signals of 16 s that keep 91% and 99.0% without it; 0.5 keeps 99.9% of those for
    a few per cent more time. lightest: the lightest
    total mass that the bins in radius are for, over the fiducial's (given with stretches that are not ratios of
    total masses). offsets: the
    parts of a sample that the split of the power is made for (four lose nothing against eight on the events tried,
    two a part in a thousand of the effective sample size on one). options: TimeBinOption. radial_ratio: of the
    radii of two edges of the bins in radius, outside 6 M (1.1 keeps 99.92% where 1.2 keeps 99.82%, on one event)."""
    say = log or (lambda *a: None)
    E = event_arrays(tables)
    point = np.asarray(point, float)
    longest = 0.0
    if arrival_samples is None or stretches is None:
        arrival_samples, longest, lightest = prior_span(tables, point, fiducial, member_ratio)
        stretches = member_range(tables["bounds"], point, member_ratio, member_power)
    stretch_first, stretch_ratio, members = stretches
    if lightest is None:
        if member_power:
            raise ValueError("members that are not by total mass need the lightest total mass")
        lightest = stretches[0] / stretches[1]
    nd = len(E["geometry"])
    edge_table, listed, omega_ten = radial_tables(fiducial, point, E["f_wave"], lightest, ratio=radial_ratio)
    if spin_steps is None:
        spin_steps = spin_steps_of(lightest * (point[0] + point[1]), E["f_ref"])
    say(f"radial bins: {len(edge_table)} edges to {edge_table[-1, 0]:.1f} M, {len(listed)} listed radii")
    head = fiducial(point, E["f_wave"], 3, None)[0]
    duration = head[0] / head[2]  # samples from the start of the fiducial's waveform to its attachment
    # the edges reach back past the start of the longest waveform that the tables are for (as far as the grid goes).
    # A segment of more samples has longer steps far from the attachment: as many edges as one of 8192.
    span = grid(E["samples"])
    reach = min(max(4.0 * duration, 1.05 * longest) + 100.0, float(-span[0]) - 10.0)
    left, right = time_edges(-reach, cap=400.0 * max(E["samples"] / 8192, 1.0))
    edges = np.r_[left, right]
    K = len(edges)
    # the carrier: the phase of each harmonic of the fiducial, and its rate before and after the table
    _, theta = carrier_phases(fiducial, point, E["f_wave"], E["samples"])
    rates = np.stack([theta[:, 1] - theta[:, 0], theta[:, -1] - theta[:, -2]]) * CARRIER_OVER
    F, _ = antenna(E, point[10], point[11], point[12], point[13])
    mode_at = mode_times(reach, precession_angle(theta[1], span, head[2], point), mode_turn)
    first_arrival = np.array([lo for lo, _ in arrival_samples], int)
    n_arrival = max(hi - lo + 1 for lo, hi in arrival_samples)
    stretch = stretch_first * stretch_ratio ** np.arange(members)
    # the reference of the split: the fiducial at time / stretch at the edges of each member, as far off the
    # arrival sample as the rows of each offset are (its carrier is taken out on the device)
    late = (np.arange(offsets) + 0.5) / offsets
    at = (edges[None, None, :] - late[None, :, None]) / stretch[:, None, None]
    y = fiducial(point, E["f_wave"], 2, at.ravel()).reshape(members, offsets, K, 8, 2)
    y = (y[..., 0] + 1j * y[..., 1]).transpose(0, 1, 3, 2)  # [member, offset, 8, K]
    reference = F[None, None, :, None, None] * y[:, :, None, :4] + (F[None, None, :, None, None] * y[:, :, None, 4:]).conj()
    to_nodes, to_pairs = node_maps(E)
    header = np.zeros(HEAD)
    header[:14] = [len(edge_table), len(listed), omega_ten, inside, pace, beyond, settled, K, len(left), members,
                   stretch_first, stretch_ratio, point[0] + point[1], n_arrival]
    header[14 : 14 + nd] = first_arrival
    header[17:26] = [len(mode_at), *spin_steps, offsets, options, span[0], len(span), member_power,
                     point[0] * point[1] / (point[0] + point[1]) ** 2]
    doubles = np.concatenate([header, edge_table.ravel(), listed.ravel(), mode_at, edges, E["response"],
                              to_nodes.ravel(), to_pairs.ravel(), rates.ravel(), theta.ravel(),
                              np.ascontiguousarray(reference).view(np.float64).ravel()])
    if not np.isfinite(doubles).all():
        raise ValueError("the time bins are not finite")
    say(f"time bins: {K} edges back to {reach:.0f} samples, {len(mode_at)} times of the modes, {members} members "
        f"(power {member_power:.2f}), spin steps {spin_steps[0]} and {spin_steps[1]}, {n_arrival} arrival samples")
    return {"doubles": doubles, "edges": K, "members": members, "offsets": offsets, "arrivals": n_arrival}
