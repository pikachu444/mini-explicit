# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Draw verification SVGs from CPU float64 cases and the full tube matrix.

Run from a development checkout. Reuse the test drivers and native deck writer
so the manual cannot silently drift to a different mesh or contact definition.
"""

from __future__ import annotations

import argparse
import csv
from html import escape
from math import ceil, floor, log10
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".warp_cache"))

from examples.m9_contact import ironing, perforation
from examples.taylor_bar.mesh import build_taylor_bar_abaqus_model
from miniexp import STATUS_OK, Model, RunResult, Solver, SolverConfig
from miniexp.io.rad import load_rad
from test_m9_benchmarks import _Trace, _simulate
from test_m9_native import _Trajectory, _deck, _native

INK, MUTED, GRID = "#0f172a", "#475569", "#cbd5e1"
BLUE, ORANGE, TEAL = "#1d4ed8", "#c2410c", "#0f766e"


class Figure:
    """Coordinates are in an 840-unit viewBox. No document-wide CSS or IDs."""

    def __init__(self, title: str, height: int, description: str):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 {height}" '
            'font-family="Segoe UI, Malgun Gothic, Arial, sans-serif" role="img">',
            f'<title>{escape(title)}</title><desc>{escape(description)}</desc>',
            f'<rect width="840" height="{height}" rx="12" fill="#f8fafc" stroke="{GRID}"/>',
        ]
        self.text(24, 32, title, 18, bold=True)

    def text(self, x: float, y: float, label: str, size: int = 13,
             color: str = INK, anchor: str = "start", bold: bool = False) -> None:
        self.lines.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(label)}</text>'
        )

    def path(self, points, color: str = GRID, width: float = 1,
             dash: str = "", fill: str = "none") -> None:
        coords = np.asarray(points)
        if not np.isfinite(coords).all():
            raise ValueError("Non-finite figure coordinates")
        vertices = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        pattern = f' stroke-dasharray="{dash}"' if dash else ""
        end = " Z" if fill != "none" else ""
        self.lines.append(
            f'<path d="M{vertices}{end}" stroke="{color}" stroke-width="{width}"'
            f' stroke-linejoin="round" fill="{fill}"{pattern}/>'
        )

    def legend(self, left: str, right: str) -> None:
        for x, label, color, dash in [(540, left, BLUE, ""), (678, right, ORANGE, "7 5")]:
            self.path([(x, 27), (x + 28, 27)], color, 2.6, dash)
            self.text(x + 35, 32, label, 13, color, bold=True)

    def save(self, name: str) -> None:
        path = ROOT / "docs" / "figures" / f"verify_{name}.svg"
        path.write_text("\n".join([*self.lines, "</svg>", ""]), encoding="utf-8", newline="\n")


def chart(fig: Figure, x: int, y: int, height: int, title: str, note: str,
          xticks: list[float], yticks: list[float], curves: list[tuple],
          xlabel: str = "시간 (µs)", xscale: float = 1e6) -> None:
    """Plot histories on the declared axes. Dashes expose coincident histories."""
    w = 326
    fig.text(x, y - 16, title, 14, bold=True)
    fig.text(x + w, y - 16, note, 12, MUTED, "end")
    lo, hi = yticks[0], yticks[-1]
    for value in yticks:
        v = y + height * (hi - value) / (hi - lo)
        fig.path([(x, v), (x + w, v)], MUTED if value == 0 else GRID)
        fig.text(x - 9, v + 4, f"{value:g}", 12, MUTED, "end")
    for t in xticks:
        u = x + w * (t - xticks[0]) / (xticks[-1] - xticks[0])
        fig.path([(u, y + height), (u, y + height + 4)], MUTED)
        fig.text(u, y + height + 19, str(t), 12, MUTED, "middle")
    fig.text(x + w / 2, y + height + 39, xlabel, 12, MUTED, "middle")
    for times, values, color, dash in curves:
        if values.min() < lo - 1e-9 or values.max() > hi + 1e-9:
            raise ValueError(f"{title} exceeds plot limits: {values.min()} to {values.max()}")
        u = x + w * (times * xscale - xticks[0]) / (xticks[-1] - xticks[0])
        v = y + height * (hi - values) / (hi - lo)
        fig.path(np.column_stack((u, v)), color, 2.4, dash)


def solve(model: Model, frames: _Trajectory | None = None) -> RunResult:
    config = SolverConfig(device="cpu", precision="float64", allow_cpu_fallback=False,
                          energy_log_every=1 if frames is not None else 0)
    run = Solver(model, config).run(output_sink=frames)
    if run.status_code != STATUS_OK or not run.reached_t_end or run.contact_deactivations:
        raise RuntimeError(f"{model.title} stopped with status {run.status_code} at {run.final_time}")
    return run


def taylor_bar() -> None:
    model, edge, top = build_taylor_bar_abaqus_model()
    run = solve(model)
    initial, final = model.nodes * 1000, run.x * 1000
    dl = initial[top, 2] - final[top, 2]
    dr = final[edge, 1] - initial[edge, 1]
    dr_max = np.hypot(final[:, 0], final[:, 1]).max() - initial[edge, 1]
    records = run.energy_history.records
    ke0 = records[0].kinetic_energy
    ratio, hg = records[-1].total_energy / ke0, records[-1].hourglass_energy / ke0
    print(f"Taylor ({run.cycles} cycles): dL={dl:.9f} mm, dR91={dr:.9f} mm, "
          f"dRmax={dr_max:.9f} mm, E/KE0={ratio:.9f}, HG/KE0={hg:.7%}")
    fig = Figure("M1   구리봉 충돌  ·  2,700 hex8", 365,
                 "x = 0 단면을 중심축에 대칭으로 표시했다. 충돌면의 반경 증가량은 두 비교 범위보다 작다.")
    fig.legend(f"{run.final_time * 1e6:g} µs", "초기 형상")
    # Sort each original x=0 row by radius. Carry these node IDs through
    # deformation so even a folded lip follows the material boundary.
    plane = np.flatnonzero(np.abs(initial[:, 0]) < 1e-8)
    levels = np.unique(initial[plane, 2])
    rows = plane[np.lexsort((initial[plane, 1], initial[plane, 2]))].reshape(len(levels), -1)
    for sign in (-1, 1):
        section = final[rows][:, :, [2, 1]] * [11.5, sign * 11.5] + [36, 180]
        for line in [*section[::3], *section.transpose(1, 0, 2)]:
            fig.path(line, "#93c5fd", .8)
        fig.path(np.vstack((section[0], section[1:, -1], section[-1, -2::-1])), BLUE, 2)
    length, radius = initial[top, 2] * 11.5, initial[edge, 1] * 11.5
    fig.path([(36, 180 - radius), (36 + length, 180 - radius),
              (36 + length, 180 + radius), (36, 180 + radius)], ORANGE, 2, "7 5")
    fig.path([(24, 180), (423, 180)], MUTED, 1, "3 4")
    fig.text(36, 66, "충돌면", 12, MUTED, "middle")
    fig.text(220, 66, "x = 0 단면  ·  축 방향 z (mm)", 13, MUTED, "middle")
    fig.path([(36, 282), (36 + length, 282)], MUTED)
    for z in (0, 10, 20, 30):
        x = 36 + z * 11.5
        fig.path([(x, 282), (x, 287)], MUTED)
        fig.text(x, 301, str(z), 12, MUTED, "middle")
    fig.text(277, 114, f"중심 길이 {final[top, 2]:.6f} mm", 13, BLUE, "middle", True)
    fig.text(277, 250, f"끝단 반경 {final[edge, 1]:.6f} mm", 13, BLUE, "middle", True)
    # Abaqus 2026, Impact of a copper rod, Table 2 (all six C3D8R rows).
    # The original project targets in test_m1_hex8_taylor.py differ.
    for y, label, value, published, target in [
        (82, "중심축 단축량 ΔL", dl, "13.08–13.19", "13.10–13.18"),
        (200, "절점 91 위치의 반경 증가량 ΔR", dr, "5.665–5.741", "5.52–6.06"),
    ]:
        fig.text(460, y, label, 14, bold=True)
        fig.text(810, y, f"{value:.6f} mm", 16, BLUE, "end", True)
        fig.path([(460, y + 13), (810, y + 13)])
        fig.text(460, y + 37, "Abaqus 2026  ·  C3D8R", 13, MUTED)
        fig.text(810, y + 37, published + " mm", 13, INK, "end")
        fig.text(460, y + 61, "프로젝트 목표 범위", 13, MUTED)
        fig.text(810, y + 61, target + " mm", 13, INK, "end")
    fig.path([(24, 316), (816, 316)])
    fig.text(420, 344, f"최대 반경 증가량 {dr_max:.6f} mm     ·     E / KE₀  {ratio:.6f}     ·     HG / KE₀  {hg:.3%}",
             14, MUTED, "middle", True)
    fig.save("taylor_bar")


def trace(model: Model) -> _Trace:
    model.output.dt_vtk = model.output.dt_max / 10
    return _simulate(model, "cpu")


def sliding() -> None:
    fig = Figure("M9   하중을 받는 블록의 미끄럼  ·  μ = 0.25", 456,
                 "두 마찰 법칙의 속도와 누적 마찰 소산 곡선이 거의 겹친다. 아래 그래프는 두 결과의 차이다.")
    fig.legend("viscous", "incremental")
    velocity, energy = [], []
    for form, color, dash in [("viscous", BLUE, ""), ("incremental", ORANGE, "7 5")]:
        t = trace(ironing(form))
        r = t.run
        records = r.energy_history.records
        half = np.array([s.time - .5 * s.dt for s in records])
        vx = np.average(t.v[:, :48, 0], axis=1, weights=r.mass[:48])
        work = -np.array([s.contact_friction_work for s in records])
        velocity.append((half, vx, color, dash))
        energy.append((t.time, work, color, dash))
        dx = (t.x[-1, :16, 0] - t.x[0, :16, 0]).min() * 1000
        print(f"{form} ({r.cycles} cycles): vx={vx[-1]:.9f} m/s, "
              f"dissipation={work[-1]:.9f} J, min travel={dx:.9f} mm")
    ticks = [0, 100, 200, 300, 400, 460]
    for x, title, unit, curves, limits, diff_unit, diff_limits in [
        (60, "질량중심 속도", "m/s", velocity, [50, 52, 54, 56, 58, 60], "mm/s", [0, 2, 4, 6, 8]),
        (474, "누적 마찰 소산", "J", energy, [0, 3, 6, 9, 12], "mJ", [-9, -6, -3, 0]),
    ]:
        (time, a, *_), (other_time, b, *_) = curves
        np.testing.assert_array_equal(time, other_time)
        chart(fig, x, 100, 136, f"{title} ({unit})", f"최종 표본  {time[-1]*1e6:g} µs", ticks, limits, curves)
        fig.text(x, 60, f"{a[-1]:.6f} {unit}", 14, BLUE, bold=True)
        fig.text(x + 145, 60, f"{b[-1]:.6f} {unit}", 14, ORANGE, bold=True)
        chart(fig, x, 319, 79, f"incremental − viscous ({diff_unit})", "", ticks,
              diff_limits, [(time, (b - a) * 1000, TEAL, "")])
    fig.save("m9_sliding")


def punch_exit() -> None:
    model = perforation()
    t = trace(model)
    r = t.run
    punch, sheet = (conn for _, conn in r.cell_blocks)
    alive = t.active[:, len(punch):].astype(bool)
    live = sheet[alive[-1]]
    deleted = sheet[~alive[-1]]
    center = np.arange(len(sheet)).reshape(6, 6)[2:4, 2:4].ravel()
    failure_times = t.time[np.unique(np.argmax(~alive[:, center], axis=0))] * 1e6
    xyz = r.x * 1000
    ids = np.unique(punch)
    vz = np.average(r.v[ids, 2], weights=r.mass[ids])
    z = np.average(xyz[ids, 2], weights=r.mass[ids])
    low, rear = xyz[live, 2].min(), xyz[ids, 2].max()
    gap = low - rear
    print(f"Perforation ({r.cycles} cycles): {len(deleted)} deleted, {len(live)} live, "
          f"central failure times={failure_times} us, COM z={z:.9f} mm, "
          f"vz={vz:.9f} m/s, clearance={gap:.9f} mm")
    fig = Figure("M9   강철 충격체의 알루미늄 판 관통  ·  Idel = 2", 414,
                 "왼쪽은 변형된 판과 삭제된 요소의 초기 위치, 오른쪽은 판 아래로 빠져나간 충격체의 계산 위치이다.")
    fig.text(810, 32, f"{r.final_time * 1e6:g} µs", 16, MUTED, "end", True)
    fig.text(184, 64, "평면도  ·  X–Y", 14, INK, "middle", True)
    fig.text(586, 64, "측면도  ·  X–Z", 14, INK, "middle", True)
    # Deleted quads have no final geometry. Mark their original footprint
    # behind the live mesh, never the free flight of zero-mass orphan nodes.
    plan = xyz[:, :2] * [4.3, -4.3] + [184, 211]
    original = model.nodes[:, :2] * [4300, -4300] + [184, 211]
    for cell in deleted:
        p = original[cell]
        fig.path(p, ORANGE, 1, "4 3", "#ffedd5")
        for a, b in ((0, 2), (1, 3)):
            fig.path([p[a], p[b]], ORANGE, 1)
    side = xyz[:, [0, 2]] * [5.7, -5.7] + [574, 117]
    for cell in live:
        fig.path(plan[cell], BLUE, 1.3, fill="#dbeafe")
        fig.path(side[cell], BLUE, 1, fill="#dbeafe")
    # The front of this structured punch is the row with minimum initial y.
    for cell in punch:
        face = cell[[0, 1, 5, 4]]
        if np.allclose(model.nodes[face, 1], model.nodes[ids, 1].min()):
            fig.path(side[face], TEAL, 1.5, fill="#99f6e4")
    for value in (0, -10, -20, -30):
        y = 117 - 5.7 * value
        fig.path([(387, y), (396, y)], MUTED)
        fig.text(380, y + 4, str(value), 12, MUTED, "end")
    fig.text(380, 92, "Z (mm)", 12, MUTED, "end")
    for value in (low, rear):
        y = 117 - 5.7 * value
        fig.path([(615, y), (778, y)], MUTED, 1, "4 3")
    fig.text(780, 122 - (low + rear) * 2.85, f"{gap:.3f} mm", 12, INK, "end", True)
    fig.text(648, 246, "충격체 질량중심", 13, TEAL, bold=True)
    fig.text(648, 268, f"Z = {z:.6f} mm", 13, TEAL)
    fig.text(184, 366, f"잔존 {len(live)}개", 14, BLUE, "end", True)
    fig.text(196, 366, f"×  삭제 {len(deleted)}개", 14, ORANGE, bold=True)
    fig.text(184, 391, "× 표시는 삭제된 쉘의 초기 위치", 12, MUTED, "middle")
    fig.text(586, 344, f"이탈 속도  {vz:.6f} m/s", 15, TEAL, "middle", True)
    fig.text(586, 370, f"잔존 판 최저점과 충격체 후단의 Z 간격  {gap:.6f} mm", 13, MUTED, "middle")
    fig.save("m9_perforation")


def oblique() -> None:
    """Use the time bases and normalizations of test_native_type7."""
    frames = _Trajectory()
    with TemporaryDirectory(prefix="verify-type7-") as temp:
        folder = Path(temp) / "xpull"
        history, vtk, cycles = _native(folder, *_deck("oblique"))
        model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
        run = solve(model, frames)

    rows = list(csv.DictReader(history.decode("latin1").splitlines()))

    def column(name: str) -> np.ndarray:
        return np.array([float(row[name]) for row in rows])

    time = column("time")
    ke, ie = column("KINETIC ENERGY"), column("INTERNAL ENERGY")
    stamp = float(vtk.split("TIME 1 1 double\n")[1].split()[0])
    free_travel = 10 * stamp
    # The fixed plate contributes no momentum. Recover the projectile mass
    # from the initial 10 m/s velocity, then integrate the native TH samples.
    momentum = np.column_stack([column(axis + "-MOMENTUM") for axis in "XZ"])
    mass = momentum[0, 0] / 10
    np.testing.assert_allclose(run.mass[:48].sum(), mass, rtol=1e-6)
    dx = .5 * (momentum[:-1] + momentum[1:]) * np.diff(time)[:, None] / mass
    native = np.vstack([np.zeros(2), np.cumsum(dx, axis=0)])
    com = np.average(frames.points, axis=1, weights=run.mass[:48])
    records = run.energy_history.records
    half = [s.time - .5 * s.dt for s in records]
    if not (time[0] == frames.times[0] == 0 and 0 < stamp < time[-1] <= min(half[-1], frames.times[-1])
            and np.all(np.diff(time) > 0)):
        raise ValueError("The native and mini-explicit comparison clocks do not overlap as expected")
    mini_ke = np.interp(time, half, [s.kinetic_energy for s in records])
    mini_ie = np.interp(time, [s.time for s in records], [s.internal_energy for s in records])
    mini_x, mini_z = [np.interp(time, frames.times, d) for d in (com - com[0])[:, [0, 2]].T]
    print(f"Oblique (OpenCourant/mini): {cycles}/{run.cycles} cycles, {len(time)} TH samples, "
          f"last TH={time[-1]*1e6:.8f} us, last animation={stamp*1e6:.8f} us, "
          f"KE0={ke[0]:.9f} J, peak IE={ie.max():.9f}/{mini_ie.max():.9f} J, "
          f"friction={column('FRICTIONAL CONTACT ENERGY')[-1]:.9f}/{-records[-1].contact_friction_work:.9f} J")
    fig = Figure("M9   사선 충돌  ·  TYPE7  /  μ = 0.2", 572,
                 "운동에너지, 내부에너지와 질량중심의 X·Z 변위를 네이티브 출력 시각에서 비교했다.")
    fig.legend("mini-explicit", "OpenCourant")
    for x, y, label, ref, mini, scale, ticks in [
        (60, 92, "운동에너지 (J)", ke, mini_ke, ke[0], [0, 4, 8, 12, 16]),
        (474, 92, "내부에너지 (J)", ie, mini_ie, ke[0], [0, .2, .4, .6, .8]),
        (60, 328, "질량중심 ΔX (mm)", native[:, 0] * 1000, mini_x * 1000, free_travel * 1000, [0, .2, .4, .6]),
        (474, 328, "질량중심 ΔZ (mm)", native[:, 1] * 1000, mini_z * 1000, free_travel * 1000,
         [-.2, -.1, 0, .1, .2, .3]),
    ]:
        err = np.max(np.abs(mini - ref)) / scale
        print(f"{label}: max error={err:.8%}, range={min(ref.min(), mini.min()):.7f}..{max(ref.max(), mini.max()):.7f}")
        chart(fig, x, y, 157, label, f"최대 오차  {err:.8%}", [0, 20, 40, 60, 80], ticks,
              [(time, mini, BLUE, ""), (time, ref, ORANGE, "7 5")])
    fig.text(420, 553, f"오차 기준량     ·     초기 운동에너지 {ke[0]:g} J     ·     자유 이동 거리 {free_travel*1000:.6f} mm",
             13, MUTED, "middle")
    fig.save("m9_native_oblique")


def strip_response() -> None:
    """Plot the two bounding meshes, retaining both branches and gap peaks."""
    from examples.m10_strip import MESHES
    from test_m10_strip import simulate_strip

    loads, gaps = [], []
    for n, color, dash in [(MESHES[0], BLUE, ""), (MESHES[-1], ORANGE, "7 5")]:
        trace = simulate_strip(n)
        start = np.arange(0, len(trace.time), 16)
        sample = np.unique(np.r_[start, trace.stroke.argmax(), len(trace.time)-1])
        loads.append((trace.stroke[sample], trace.force[sample], color, dash))
        gaps.append((trace.time[start], 100*np.maximum.reduceat(trace.compression, start), color, dash))
    fig = Figure("M10   곡선 스트립의 준정적 좌굴과 제하", 337,
                 "20개와 28개 쉘의 하중과 상단 변위, 접촉 중 간격 압축률을 비교한다.")
    fig.legend("20개 쉘", "28개 쉘")
    chart(fig, 64, 91, 166, "상단 하중 (N)", "가압과 제하",
          [-.05, 0, .1, .2, .3, .35], [0, 3, 6, 9, 12], loads, "상단 변위 (mm)", 1e3)
    chart(fig, 472, 91, 166, "간격 압축률 (%)", "16증분별 최댓값",
          [0, 500, 1000, 1500, 2000, 2500, 3000], [0, .05, .1, .15, .2, .25], gaps)
    fig.text(420, 320, "상단이 약 0.232 mm 이동하면 두 굽힘부가 닿고, 최대 하중을 지나 제하 중에 다시 분리됩니다.",
             13, MUTED, "middle")
    fig.save("m10_strip")


def native_fold() -> None:
    from test_m10_native import CASES, collect_reference, compare_reference

    fig = Figure("M10   곡면 쉘의 자기 접촉", 565,
                 "동일 입력을 사용한 두 솔버의 운동에너지와 최대 간격 압축률.")
    fig.legend("mini-explicit", "OpenCourant")
    for case, y, name in zip(CASES, (92, 328), ("반원통 · tri3", "곡면 · shell4"), strict=True):
        with TemporaryDirectory(prefix="verify-m10-") as temp:
            ref = collect_reference(Path(temp) / "xpull", case)
            q = compare_reference(ref, "cpu", "float64")
        for x, field, label, scale, ticks in [
            (64, "ke", "운동에너지 (mJ)", 1e3, [0, 10, 20, 30, 40, 50]),
            (472, "pg", "간격 압축률 (%)", 100, [0, .5, 1, 1.5, 2, 2.5]),
        ]:
            chart(fig, x, y, 157, label, name, [0, 2, 4, 6, 8], ticks,
                  [(q["time"], scale*q["mini_" + field], BLUE, ""),
                   (q["time"], scale*q["native_" + field], ORANGE, "7 5")])
    fig.save("m10_native")


def precontact_response(results: Path) -> None:
    """Use the two every-step archives written by tests/m10_precontact.py."""
    from examples.m10_tube import THICKNESS

    fig = Figure("M10   자기 접촉 전의 충격 응답", 580,
                 "80 ns 고정 증분. 전단 절점 40개의 평균 높이와 첫 쉘의 응력, 전단력 및 굽힘 모멘트.")
    fig.legend("CPU f64", "OpenCourant")
    panels = [[], [], [], []]
    for key, color, dash in (("mini", BLUE, ""), ("native", ORANGE, "7 5")):
        with np.load(results / f"{key}.npz") as q:
            rows = slice(625, 3126)
            t = q["time"][rows]
            for curves, values in zip(panels, (
                q["DZ"][rows, :40].mean(axis=1)*1.e6, q["SY_1"][rows, 0]*1.e-6,
                q["Q2"][rows, 0]*1.e-6, q["M2"][rows, 0]*THICKNESS**2,
            ), strict=True):
                curves.append((t, values, color, dash))
    ticks = [50, 100, 150, 200, 250]
    chart(fig, 64, 90, 160, "충돌단 평균 높이 (µm)", "40개 절점", ticks,
          [0, 150, 300, 450, 600], panels[0])
    chart(fig, 472, 90, 160, "축응력 (MPa)", "쉘 1 · SY_1", ticks,
          [-450, -300, -150, 0, 150], panels[1])
    chart(fig, 64, 346, 160, "두께로 나눈 전단력 (MPa)", "쉘 1 · xz", ticks,
          [-300, -200, -100, 0, 100], panels[2])
    chart(fig, 472, 346, 160, "단위 폭당 굽힘 모멘트 (N)", "쉘 1 · M₂", ticks,
          [-250, -150, -50, 50], panels[3])
    fig.save("m10_precontact")


def tube_response(results: Path | None = None) -> None:
    """Read a single pytest run, or run all four cases and one native deck."""
    from m10_native_tube import _bin, collect_native_tube, compare_tube
    from test_m10_tube import crush

    styles = [
        ("cpu", "float64", BLUE, ""), ("cpu", "float32", "#7c3aed", "9 4"),
        ("cuda", "float64", TEAL, "4 4"), ("cuda", "float32", "#334155", "2 6"),
    ]
    if results is None:
        runs = [crush(device, precision) for device, precision, _, _ in styles]
        with TemporaryDirectory(prefix="verify-tube-") as temp:
            native = collect_native_tube(Path(temp) / "xpull")
    else:
        def read(pattern: str) -> dict[str, np.ndarray]:
            path, = results.glob(pattern)
            with np.load(path) as data:
                return dict(data)
        runs = [read(f"tube-results*/{device}-{prec}.npz") for device, prec, _, _ in styles]
        native = read("native-tube*/xpull/native.npz")

    fig = Figure("M10   사각 튜브 축압괴  ·  1,200개 쉘", 625,
                 "동일 덱의 CPU와 CUDA, OpenCourant 결과. 초기 최대 반력과 후반 접힘 시점에 차이가 있다.")
    styles.append(("OpenCourant", "", ORANGE, "7 4"))
    loads, gaps, energies, errors = [], [], [], []
    curve_errors = []
    for index, (q, (device, prec, color, dash)) in enumerate(zip([*runs, native], styles, strict=True)):
        x = 44 + index * 152
        fig.path([(x, 59), (x + 29, 59)], color, 2.6, dash)
        label = f"{device.upper()} f{prec[-2:]}" if prec else device
        fig.text(x + 36, 64, label, 13, color, bold=True)
        if prec:
            curve_errors.append(compare_tube(native, q)["l2"])
        t = q["time"]
        aligned = _bin(t, q["impulse"], q["travel"], native["time"][-1])
        loads.append((aligned["stroke"].repeat(2)[1:-1], aligned["force"].repeat(2)*.001, color, dash))
        # Keep the maxima in every block. Native samples are less frequent.
        bins = np.arange(0, len(t)-1, 32 if prec else 10)
        gaps.append((t[1:][bins], np.maximum.reduceat(q["compression"], bins)*100, color, dash))
        sample = np.r_[bins, len(t)-1]
        energies.append((t[sample], q["ie"][sample]*.001, color, dash))
        errors.append((t[bins], np.maximum.reduceat(abs(q["balance"]-1), bins)*100, color, dash))
    ticks = [0, 500, 1000, 1500, 2000, 2500, 2750]
    chart(fig, 64, 115, 157, "벽 반력 (kN)", "10 µs 구간 평균",
          [0, 20, 40, 60, 80, 100], [0, 50, 100, 150, 200], loads, "후단 이동량 (mm)", 1e3)
    chart(fig, 472, 115, 157, "간격 압축률 (%)", "구간 최댓값", ticks, [0, 1, 2, 3, 4, 5], gaps)
    chart(fig, 64, 360, 157, "내부에너지 (kJ)", "IE", ticks, [0, 1, 2, 3, 4, 5], energies)
    chart(fig, 472, 360, 157, "에너지 수지 편차 (%)", "구간 최댓값", ticks,
          [0, .03, .06, .09, .12, .15], errors)
    fig.text(420, 594, f"네 조합의 전체 반력 곡선 L₂ 오차는 {min(curve_errors):.2%}–{max(curve_errors):.2%}입니다. 허용 한계는 15%입니다.",
             13, MUTED, "middle")
    fig.save("m10_tube")


def _ticks(*arrays: np.ndarray) -> list[float]:
    """Give all curves in a panel a shared, zero-inclusive engineering scale."""
    values = np.concatenate([np.ravel(a) for a in arrays])
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite verification sample")
    low, high = min(0., values.min()), max(0., values.max())
    if low == high:
        raise ValueError("Expected a nonzero verification signal")
    target = (high - low) / 4
    decade = 10. ** floor(log10(target))
    step = min((k * decade for k in (1, 2, 2.5, 4, 5, 10)), key=lambda s: abs(s - target))
    ticks = [float(f"{i * step:.8g}") for i in range(floor(low / step), ceil(high / step) + 1)]
    return [int(v) if v.is_integer() else v for v in ticks]


def contact_patch() -> None:
    """Plot the held load at each lower patch node, including the free edges."""
    from examples.m105a_patch import CELLS, PRESSURE, WIDTH
    from test_m105a_patch import measure_patch

    cases = (("hex8", "type24"), ("tet4", "type25"))
    runs = [measure_patch(kind, 2, law, False, "cpu", "float64") for kind, law in cases]
    # The outlines below identify the same nine test stations as measure_patch.
    if CELLS != 8 or any(r.pressure.shape != (9, 9) for r in runs):
        raise ValueError("Update the CGS-1 central pressure stations for the changed mesh")
    positions = np.linspace(-.5 * WIDTH, .5 * WIDTH, CELLS + 1) * 1e3
    fig = Figure("M10.5a   CGS-1 파생 시험  ·  2:1 비정합 격자", 454,
                 "등분포 압력과 각 절점 접촉압의 차이. 테두리 안의 중앙 9개 절점에서 평균과 변동계수를 구한다.")
    fig.text(814, 32, "가압 유지 구간 평균  ·  CPU 배정도", 13, MUTED, "end")
    error = 100 * (np.stack([r.pressure for r in runs]) / PRESSURE - 1.)
    limit = _ticks(abs(error))[-1]

    def shade(value: float) -> str:
        # The neutral color is the applied pressure, independent of the solution.
        end = np.array((29, 78, 216) if value < 0 else (194, 65, 12))
        rgb = np.rint(255 + (end - 255) * abs(value) / limit).astype(int)
        return "#%02x%02x%02x" % tuple(rgb)

    for x, (kind, law), r, field in zip((74, 520), cases, runs, error, strict=True):
        fig.text(x + 126, 68, f"{kind}  ·  {law.upper()}", 15, INK, "middle", True)
        fig.text(x - 10, 75, "y (mm)", 12, MUTED, "end")
        for (j, i), value in np.ndenumerate(field):
            u, v = x + 28 * i, 86 + 28 * (8 - j)
            fig.lines.append(
                f'<rect x="{u}" y="{v}" width="28" height="28" fill="{shade(value)}" '
                f'stroke="{GRID}" stroke-width=".6"><title>'
                f'({positions[i]:g}, {positions[j]:g}) mm · {r.pressure[j, i]*1e-6:.6f} MPa</title></rect>'
            )
        fig.path([(x+84, 170), (x+168, 170), (x+168, 254), (x+84, 254), (x+84, 170)], INK, 2)
        for i in range(0, 9, 2):
            fig.text(x - 10, 328 - i*28, f"{positions[i]:g}", 12, MUTED, "end")
            fig.text(x + 14 + i*28, 354, f"{positions[i]:g}", 12, MUTED, "middle")
        fig.text(x + 126, 373, "x (mm)", 12, MUTED, "middle")
        mean = r.pressure[3:6, 3:6].mean() * 1e-6
        fig.text(x + 126, 404, f"중앙부 평균 {mean:.5f} MPa  ·  CV {r.cv:.3%}", 14, INK, "middle", True)
        fig.text(x + 126, 429, f"전체 반력 {r.reaction:.2f} N  ·  오차 {r.reaction_error:.3%}",
                 13, MUTED, "middle")
    fig.text(412, 111, "압력 편차 (%)", 13, INK, "middle", True)
    for i in range(40):
        fig.lines.append(f'<rect x="382" y="{128+4*i}" width="18" height="4" '
                         f'fill="{shade(limit*(1-(i+.5)/20))}"/>')
    for i in range(5):
        fig.text(409, 132 + 40*i, f"{limit*(1-i/2):g}", 12, MUTED)
    fig.text(412, 312, f"기준 {PRESSURE*1e-6:g} MPa", 13, MUTED, "middle")
    fig.save("m105a_cgs1")


def hertz_response() -> None:
    """Compare the measured contact band with the analytic line-load solution."""
    from examples.m105a_hertz import run_hertz

    r = run_hertz("type25", device="cpu", precision="float64")
    print(f"Hertz refinement: width error {r.width_error:.5%}, peak error {r.peak_error:.5%}, "
          f"reaction error {r.reaction_error:.5%}, L2 {r.profile_error:.5%}, "
          f"HG/IE {r.hg_history_max:.5%} (hold {r.hg_fraction:.5%}), KE/IE {r.kinetic_ratio:.5%}, "
          f"p/h {r.penetration_ratio:.7g}, balance {r.balance_error:.5%}, onset {r.onset.tolist()}")
    fig = Figure("M10.5a   CGS-3 파생 시험  ·  Hertz 선접촉", 374,
                 "왼쪽은 원통의 접촉압과 해석해, 오른쪽은 중심에서 외곽으로 접촉이 시작되는 시각이다.")
    x = r.x / r.analytic_width
    chart(fig, 62, 99, 162, "접촉압 (MPa)", f"상대 L₂ 오차 {r.profile_error:.2%}",
          _ticks(x), _ticks(r.pressure * 1e-6, r.reference * 1e-6),
          [(x, r.pressure * 1e-6, BLUE, ""), (x, r.reference * 1e-6, ORANGE, "7 5")],
          "중심에서의 위치  x / a", 1.)
    stations = np.arange(4) / 4
    chart(fig, 473, 99, 162, "접촉 개시 시각 (ms)", "최대 해석 압력의 0.1%",
          stations.tolist(), _ticks(r.onset * 1e3),
          [(stations, r.onset[0]*1e3, BLUE, ""), (stations, r.onset[1]*1e3, ORANGE, "7 5")],
          "중심에서의 거리  |x| / a", 1.)
    for start, labels in [(62, ("TYPE25", "Hertz 해석해")), (473, ("왼쪽", "오른쪽"))]:
        for offset, label, color, dash in [(0, labels[0], BLUE, ""), (145, labels[1], ORANGE, "7 5")]:
            u = start + offset
            fig.path([(u, 55), (u + 27, 55)], color, 2.6, dash)
            fig.text(u + 34, 60, label, 13, color, bold=True)
    fig.path([(24, 316), (816, 316)])
    fig.text(420, 339, f"접촉 반폭  {1e3*r.half_width:.3f} mm  ·  해석해 a = {1e3*r.analytic_width:.3f} mm"
             f"      최대 접촉압  {1e-6*r.pressure.max():.4f} MPa  ·  해석해 {1e-6*r.analytic_peak:.4f} MPa",
             13, INK, "middle", True)
    fig.text(420, 361, f"CPU 배정도   ·   반력 오차 {r.reaction_error:.3%}   ·   하중 유지 중 최대 HG / IE {r.hg_fraction:.3%}",
             13, MUTED, "middle")
    fig.save("m105a_cgs3")


def block_impact() -> None:
    """Use the force and independent geometric penetration on the same clock."""
    from test_m105a_impact import simulate_impact

    fig = Figure("M10.5a   두 탄성 블록의 정면 충돌", 560,
                 "정합·비정합 격자에서 측정한 법선 반력과 관입량의 시간 이력.")
    fig.legend("정합", "2:1 비정합")
    for y, kind, law in [(92, "hex8", "type24"), (328, "tet4", "type25")]:
        traces = [simulate_impact(kind, law, nonmatching=m, device="cpu", precision="float64")
                  for m in (False, True)]
        ticks = _ticks(*(q.time * 1e6 for q in traces))
        for x, key, scale, title in [(64, "reaction", 1e-3, "법선 반력 (kN)"),
                                     (472, "penetration", 1e6, "최대 관입량 상한 (µm)")]:
            curves = [(q.time, scale * getattr(q, key), color, dash)
                      for q, color, dash in zip(traces, (BLUE, ORANGE), ("", "7 5"), strict=True)]
            chart(fig, x, y, 157, title, f"{kind}  ·  {law.upper()}", ticks,
                  _ticks(*(c[1] for c in curves)), curves)
    fig.save("m105a_blocks")


def native_blocks() -> None:
    """Generate one native history per deck and reuse the Tier 3 clock alignment."""
    from test_m105a_native import CASES, collect_reference, compare_reference

    fig = Figure("M10.5a   동일 입력의 법선 반력 비교", 580,
                 "두 접촉 유형과 두 요소 조합에서 공통 출력 시각의 법선 반력을 비교한다.")
    fig.legend("mini-explicit", "OpenCourant")
    for case, (x, y) in zip(CASES, [(64, 92), (472, 92), (64, 328), (472, 328)], strict=True):
        with TemporaryDirectory(prefix="verify-m105a-") as temp:
            ref = collect_reference(Path(temp) / "xpull", case)
            q = compare_reference(ref, "cpu", "float64")
        time = q["time"]
        mini, native = q["mini_force"] * 1e-3, q["native_force"] * 1e-3
        chart(fig, x, y, 157, f"{case}  ·  반력 (kN)", f"최댓값 오차 {q['peak_error']:.2%}",
              _ticks(time * 1e6), _ticks(mini, native),
              [(time, mini, BLUE, ""), (time, native, ORANGE, "7 5")])
    fig.text(420, 558, "OpenCourant 반력은 두 블록의 질량중심 위치에서 추정했습니다. mini-explicit은 접촉 절점의 힘을 합산했습니다.",
             13, MUTED, "middle")
    fig.save("m105a_native")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m105a", action="store_true", help="Only regenerate the symmetric contact figures")
    parser.add_argument("--m10", action="store_true", help="Only regenerate the self-contact figures")
    parser.add_argument("--strip", action="store_true", help="Only regenerate the M10 strip figure")
    parser.add_argument("--tube-results", type=Path, help="Only redraw the tube from one pytest base temp directory")
    parser.add_argument("--precontact-results", type=Path, help="Redraw the 80 ns pre-contact traces")
    args = parser.parse_args()
    if args.precontact_results:
        precontact_response(args.precontact_results)
        sys.exit(0)
    if args.tube_results:
        tube_response(args.tube_results)
        sys.exit(0)
    if not (args.m10 or args.strip):
        contact_patch()
        hertz_response()
        block_impact()
        native_blocks()
        if args.m105a:
            sys.exit(0)
        oblique()
        sliding()
        punch_exit()
        taylor_bar()
    strip_response()
    if not args.strip:
        native_fold()
        tube_response()
