# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Re-run the verification cases on CPU in float64 and draw standalone SVGs.

Run from a development checkout. Reuse the test drivers and native deck writer
so the manual cannot silently drift to a different mesh or contact definition.
"""

from __future__ import annotations

import csv
from html import escape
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
          xticks: list[int], yticks: list[float], curves: list[tuple]) -> None:
    """Plot time in microseconds. Dashed overlays expose coincident histories."""
    w = 326
    fig.text(x, y - 16, title, 14, bold=True)
    fig.text(x + w, y - 16, note, 12, MUTED, "end")
    lo, hi = yticks[0], yticks[-1]
    for value in yticks:
        v = y + height * (hi - value) / (hi - lo)
        fig.path([(x, v), (x + w, v)], MUTED if value == 0 else GRID)
        fig.text(x - 9, v + 4, f"{value:g}", 12, MUTED, "end")
    for t in xticks:
        u = x + w * t / xticks[-1]
        fig.path([(u, y + height), (u, y + height + 4)], MUTED)
        fig.text(u, y + height + 19, str(t), 12, MUTED, "middle")
    fig.text(x + w / 2, y + height + 39, "시간 (µs)", 12, MUTED, "middle")
    for times, values, color, dash in curves:
        if values.min() < lo - 1e-9 or values.max() > hi + 1e-9:
            raise ValueError(f"{title} exceeds plot limits: {values.min()} to {values.max()}")
        u = x + w * times * 1e6 / xticks[-1]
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


if __name__ == "__main__":
    oblique()
    sliding()
    punch_exit()
    taylor_bar()
