"""Generación de gráficas comparativas y diagramas de Gantt con `matplotlib`.

Todas las figuras se renderizan mediante el backend sin pantalla `Agg` y usan
etiquetas, títulos y leyendas en español alineadas con `GLOSSARY.md`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from hospital_planner.benchmark import (
    BenchmarkReport,
    BenchmarkRunMetrics,
    PolicyName,
)
from hospital_planner.models import ResourceKind, Severity, SimulationResult

POLICY_LABELS: dict[PolicyName, str] = {
    "greedy": "Greedy",
    "ucs": "UCS",
    "astar": "A*",
    "expectimax": "Expectimax",
    "minimax": "Minimax (α-β)",
}

SEVERITY_COLORS: dict[Severity, str] = {
    3: "#d62728",  # Rojo: crítico (Quirófano)
    2: "#ff7f0e",  # Naranja: urgente (Box)
    1: "#1f77b4",  # Azul: leve (Sala de espera -> Box)
}


def _save_figure(fig: Figure, output_path: Path, dpi: int = 150) -> Path:
    """Renderiza una figura `matplotlib` a PNG en modo headless y devuelve su ruta."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.tight_layout()
    fig.savefig(output_path, format="png", dpi=dpi)
    return output_path


def _runs_by_policy(
    report: BenchmarkReport,
    profile: str | None = None,
) -> tuple[list[PolicyName], dict[PolicyName, list[BenchmarkRunMetrics]]]:
    """Agrupa las ejecuciones de un informe por política (opcionalmente filtrando perfil)."""
    policies = list(report.policies)
    grouped: dict[PolicyName, list[BenchmarkRunMetrics]] = {p: [] for p in policies}
    for run in report.runs:
        if profile is not None and run.profile != profile:
            continue
        if run.policy in grouped:
            grouped[run.policy].append(run)
    return policies, grouped


def _mean_std_attr(
    runs: Sequence[BenchmarkRunMetrics], attr: str
) -> tuple[float, float]:
    """Calcula media y desviación estándar de un atributo numérico sobre ejecuciones."""
    if not runs:
        return 0.0, 0.0
    arr = np.asarray([getattr(r, attr) for r in runs], dtype=float)
    return float(np.mean(arr)), float(np.std(arr))


def _profile_suffix(report: BenchmarkReport, profile: str | None) -> str:
    """Devuelve sufijo descriptivo de perfil para títulos de gráficas."""
    if profile is not None:
        return f" — Perfil: {profile}"
    if len(report.profiles) == 1:
        return f" — Perfil: {report.profiles[0]}"
    return f" — Perfiles: {', '.join(report.profiles)}"


def _plot_cost_comparison(
    report: BenchmarkReport,
    output_path: Path,
    *,
    profile: str | None = None,
) -> Path:
    """Genera la comparativa de coste total desglosado (espera, Buffer y cierre)."""
    policies, grouped = _runs_by_policy(report, profile=profile)
    labels = [POLICY_LABELS[p] for p in policies]
    x = np.arange(len(policies))

    wait_means = np.array([_mean_std_attr(grouped[p], "waiting_cost")[0] for p in policies])
    buf_means = np.array([_mean_std_attr(grouped[p], "buffer_cost")[0] for p in policies])
    close_means = np.array([_mean_std_attr(grouped[p], "closing_cost")[0] for p in policies])
    total_stats = [_mean_std_attr(grouped[p], "total_cost") for p in policies]
    total_means = np.array([m for m, _ in total_stats])
    total_stds = np.array([s for _, s in total_stats])

    fig = Figure(figsize=(9, 5))
    ax = fig.add_subplot(111)
    width = 0.55

    ax.bar(x, wait_means, width, label="Coste de espera", color="#1f77b4")
    ax.bar(
        x,
        buf_means,
        width,
        bottom=wait_means,
        label="Coste de Buffer",
        color="#ff7f0e",
    )
    ax.bar(
        x,
        close_means,
        width,
        bottom=wait_means + buf_means,
        label="Coste de cierre / horas extra",
        color="#d62728",
    )
    ax.errorbar(
        x,
        total_means,
        yerr=total_stds,
        fmt="none",
        ecolor="#222222",
        capsize=4,
        linewidth=1.2,
        label="Desviación estándar (coste total)",
    )

    max_height = float(np.max(total_means + total_stds)) if len(total_means) else 1.0
    label_offset = max(1.0, max_height * 0.025)
    for idx, total in enumerate(total_means):
        ax.text(
            idx,
            total + total_stds[idx] + label_offset,
            f"{total:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(bottom=0.0, top=max(1.0, max_height * 1.15))
    ax.set_ylabel("Coste acumulado")
    ax.set_title(
        f"Coste total desglosado por política{_profile_suffix(report, profile)}",
        fontsize=11,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=9,
    )
    return _save_figure(fig, output_path)


def _plot_wait_by_severity(
    report: BenchmarkReport,
    output_path: Path,
    *,
    profile: str | None = None,
) -> Path:
    """Genera la comparativa de espera media y máxima por nivel de Gravedad."""
    policies, grouped = _runs_by_policy(report, profile=profile)
    labels = [POLICY_LABELS[p] for p in policies]
    x = np.arange(len(policies))
    width = 0.25

    fig = Figure(figsize=(11, 5))
    ax_mean = fig.add_subplot(121)
    ax_max = fig.add_subplot(122)

    severity_specs: tuple[tuple[Severity, str, str, float], ...] = (
        (3, "mean_wait_severity_3", "max_wait_severity_3", -width),
        (2, "mean_wait_severity_2", "max_wait_severity_2", 0.0),
        (1, "mean_wait_severity_1", "max_wait_severity_1", width),
    )

    for sev, mean_attr, max_attr, offset in severity_specs:
        mean_vals = [_mean_std_attr(grouped[p], mean_attr)[0] for p in policies]
        max_vals = [_mean_std_attr(grouped[p], max_attr)[0] for p in policies]
        ax_mean.bar(
            x + offset,
            mean_vals,
            width,
            label=f"Gravedad {sev}",
            color=SEVERITY_COLORS[sev],
        )
        ax_max.bar(
            x + offset,
            max_vals,
            width,
            label=f"Gravedad {sev}",
            color=SEVERITY_COLORS[sev],
        )

    ax_mean.set_xticks(x)
    ax_mean.set_xticklabels(labels, rotation=15)
    ax_mean.set_ylim(bottom=0.0)
    ax_mean.set_ylabel("Espera media (ticks)")
    ax_mean.set_title("Espera media por Gravedad")
    ax_mean.grid(axis="y", linestyle="--", alpha=0.4)
    ax_mean.legend()

    ax_max.set_xticks(x)
    ax_max.set_xticklabels(labels, rotation=15)
    ax_max.set_ylim(bottom=0.0)
    ax_max.set_ylabel("Espera máxima (ticks)")
    ax_max.set_title("Espera máxima por Gravedad")
    ax_max.grid(axis="y", linestyle="--", alpha=0.4)
    ax_max.legend()

    fig.suptitle(
        f"Tiempos de espera de Pacientes por nivel de Gravedad{_profile_suffix(report, profile)}"
    )
    return _save_figure(fig, output_path)


def _plot_occupancy_comparison(
    report: BenchmarkReport,
    output_path: Path,
    *,
    profile: str | None = None,
) -> Path:
    """Genera la comparativa de ocupación media de Quirófanos, Boxes y Doctores."""
    policies, grouped = _runs_by_policy(report, profile=profile)
    labels = [POLICY_LABELS[p] for p in policies]
    x = np.arange(len(policies))
    width = 0.25

    or_pct = [
        _mean_std_attr(grouped[p], "operating_room_occupancy")[0] * 100.0
        for p in policies
    ]
    box_pct = [
        _mean_std_attr(grouped[p], "box_occupancy")[0] * 100.0 for p in policies
    ]
    doc_pct = [
        _mean_std_attr(grouped[p], "doctor_occupancy")[0] * 100.0 for p in policies
    ]

    fig = Figure(figsize=(9, 5))
    ax = fig.add_subplot(111)
    ax.bar(x - width, or_pct, width, label="Quirófanos", color="#d62728")
    ax.bar(x, box_pct, width, label="Boxes", color="#1f77b4")
    ax.bar(x + width, doc_pct, width, label="Doctores", color="#2ca02c")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Ocupación media (%)")
    ax.set_title(
        f"Ocupación media de Quirófanos, Boxes y Doctores{_profile_suffix(report, profile)}"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    return _save_figure(fig, output_path)


def _plot_search_efficiency(
    report: BenchmarkReport,
    output_path: Path,
    *,
    profile: str | None = None,
) -> Path:
    """Genera la comparativa de nodos expandidos/evaluados, podas Alfa-Beta y tiempo."""
    policies, grouped = _runs_by_policy(report, profile=profile)
    labels = [POLICY_LABELS[p] for p in policies]
    x = np.arange(len(policies))

    nodes_means = [
        _mean_std_attr(grouped[p], "nodes_expanded")[0] for p in policies
    ]
    prunes_means = [
        _mean_std_attr(grouped[p], "alpha_beta_prunes")[0] for p in policies
    ]
    time_stats = [
        _mean_std_attr(grouped[p], "compute_time_seconds") for p in policies
    ]
    time_means = [m for m, _ in time_stats]
    time_stds = [s for _, s in time_stats]

    fig = Figure(figsize=(11, 5))
    ax_nodes = fig.add_subplot(121)
    ax_time = fig.add_subplot(122)

    width = 0.36
    ax_nodes.bar(
        x - width / 2,
        nodes_means,
        width,
        label="Nodos expandidos / evaluados",
        color="#4c72b0",
    )
    ax_nodes.bar(
        x + width / 2,
        prunes_means,
        width,
        label="Podas Alfa-Beta",
        color="#55a868",
    )
    ax_nodes.set_xticks(x)
    ax_nodes.set_xticklabels(labels, rotation=15)
    ax_nodes.set_ylim(bottom=0.0)
    ax_nodes.set_ylabel("Nodos medios por Jornada")
    ax_nodes.set_title("Eficiencia de búsqueda (UCS vs A* y podas Alfa-Beta)")
    ax_nodes.grid(axis="y", linestyle="--", alpha=0.4)
    ax_nodes.legend()

    ax_time.bar(
        x,
        time_means,
        yerr=time_stds,
        capsize=4,
        color="#8172b3",
        width=0.5,
    )
    ax_time.set_xticks(x)
    ax_time.set_xticklabels(labels, rotation=15)
    ax_time.set_ylim(bottom=0.0)
    ax_time.set_ylabel("Tiempo medio de cómputo (s)")
    ax_time.set_title("Tiempo de cómputo por Jornada")
    ax_time.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        f"Eficiencia algorítmica y coste computacional{_profile_suffix(report, profile)}"
    )
    return _save_figure(fig, output_path)


def plot_gantt(
    result: SimulationResult,
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Genera un diagrama de Gantt PNG por Quirófano y Box mostrando huecos de Buffer."""
    cfg = result.config
    rows: list[tuple[str, ResourceKind | None, int]] = []
    for idx in range(cfg.operating_rooms):
        rows.append((f"Quirófano {idx + 1}", "operating_room", idx))
    for idx in range(cfg.boxes):
        rows.append((f"Box {idx + 1}", "box", idx))

    if not rows:
        rows.append(("Sin recursos", None, 0))

    row_index_map: dict[tuple[ResourceKind, int], int] = {
        (kind, r_idx): y_pos
        for y_pos, (_, kind, r_idx) in enumerate(rows)
        if kind is not None
    }

    fig_height = max(4.0, 0.7 * len(rows) + 2.0)
    fig = Figure(figsize=(11, fig_height))
    ax = fig.add_subplot(111)

    # Fondo por tick indicando si el Buffer del tipo de recurso se preservó o se violó
    for snap in result.snapshots:
        for y_pos, (_, kind, _) in enumerate(rows):
            if kind == "operating_room":
                color = "#fadbd8" if snap.buffer_operating_room_violated else "#eafaf1"
            elif kind == "box":
                color = "#fdebd0" if snap.buffer_box_violated else "#eafaf1"
            else:
                continue
            ax.barh(
                y=y_pos,
                width=1.0,
                left=snap.tick,
                height=0.82,
                color=color,
                edgecolor="none",
                zorder=1,
            )

    max_end = cfg.shift_ticks
    for rec in result.assignments:
        y_pos = row_index_map.get((rec.resource_kind, rec.resource_index))
        if y_pos is None:
            continue
        duration = max(1, rec.end_tick - rec.start_tick)
        max_end = max(max_end, rec.end_tick)
        hatch = "///" if not rec.completed_within_shift else None
        ax.barh(
            y=y_pos,
            width=duration,
            left=rec.start_tick,
            height=0.58,
            color=SEVERITY_COLORS[rec.severity],
            edgecolor="#222222",
            linewidth=0.8,
            hatch=hatch,
            zorder=3,
        )
        bar_label = (
            rec.patient_id if duration <= 1 else f"{rec.patient_id} (G{rec.severity})"
        )
        bar_fontsize = 6.5 if duration <= 1 else 8
        ax.text(
            rec.start_tick + duration / 2.0,
            y_pos,
            bar_label,
            ha="center",
            va="center",
            color="white",
            fontsize=bar_fontsize,
            fontweight="bold",
            zorder=4,
        )

    ax.axvline(
        cfg.shift_ticks,
        color="#222222",
        linestyle="--",
        linewidth=1.2,
        zorder=5,
    )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, max(1, max_end))
    ax.set_xlabel(f"Ticks de la Jornada ({cfg.tick_minutes} min/tick)")
    ax.set_title(
        title
        if title is not None
        else (
            f"Diagrama de Gantt — Política: {result.policy_name} "
            f"(Coste total: {result.total_cost:.1f})"
        )
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=2)

    legend_handles = [
        Patch(facecolor=SEVERITY_COLORS[3], edgecolor="#222222", label="Gravedad 3 (Quirófano)"),
        Patch(facecolor=SEVERITY_COLORS[2], edgecolor="#222222", label="Gravedad 2 (Box)"),
        Patch(facecolor=SEVERITY_COLORS[1], edgecolor="#222222", label="Gravedad 1 (Box)"),
        Patch(facecolor="#eafaf1", edgecolor="#999999", label="Hueco con Buffer preservado"),
        Patch(facecolor="#fadbd8", edgecolor="#999999", label="Buffer de Quirófano violado"),
        Patch(facecolor="#fdebd0", edgecolor="#999999", label="Buffer de Box violado"),
        Patch(facecolor="#cccccc", edgecolor="#222222", hatch="///", label="Horas extra (cierre)"),
        Line2D([0], [0], color="#222222", linestyle="--", linewidth=1.2, label="Fin de Jornada"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=4,
        fontsize=8,
    )
    return _save_figure(fig, Path(output_path))


def generate_benchmark_charts(
    report: BenchmarkReport,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Genera todas las gráficas PNG comparativas y los diagramas de Gantt.

    Cuando el informe incluye múltiples perfiles, además de las gráficas
    globales y los Gantt del perfil principal, genera gráficas comparativas
    y diagramas de Gantt desglosados por cada perfil.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    charts: dict[str, Path] = {
        "cost_comparison": _plot_cost_comparison(report, out / "cost_comparison.png"),
        "wait_by_severity": _plot_wait_by_severity(report, out / "wait_by_severity.png"),
        "occupancy_comparison": _plot_occupancy_comparison(
            report, out / "occupancy_comparison.png"
        ),
        "search_efficiency": _plot_search_efficiency(
            report, out / "search_efficiency.png"
        ),
    }

    primary_profile = report.profiles[0] if report.profiles else None
    for policy, sim_result in report.representative_results.items():
        label = POLICY_LABELS.get(policy, policy)
        rep = (
            report.representative_by_profile.get((primary_profile, policy))
            if primary_profile is not None
            else None
        )
        context = (
            f"Perfil: {rep.profile}, semilla: {rep.seed}"
            if rep is not None
            else ""
        )
        context_part = f" | {context}" if context else ""
        charts[f"gantt_{policy}"] = plot_gantt(
            sim_result,
            out / f"gantt_{policy}.png",
            title=(
                f"Diagrama de Gantt — {label}{context_part} "
                f"(Coste total: {sim_result.total_cost:.1f})"
            ),
        )

    if len(report.profiles) > 1:
        for profile in report.profiles:
            charts[f"{profile}_cost_comparison"] = _plot_cost_comparison(
                report, out / f"{profile}_cost_comparison.png", profile=profile
            )
            charts[f"{profile}_wait_by_severity"] = _plot_wait_by_severity(
                report, out / f"{profile}_wait_by_severity.png", profile=profile
            )
            charts[f"{profile}_occupancy_comparison"] = _plot_occupancy_comparison(
                report, out / f"{profile}_occupancy_comparison.png", profile=profile
            )
            charts[f"{profile}_search_efficiency"] = _plot_search_efficiency(
                report, out / f"{profile}_search_efficiency.png", profile=profile
            )
            for policy in report.policies:
                rep = report.representative_by_profile.get((profile, policy))
                if rep is None:
                    continue
                label = POLICY_LABELS.get(policy, policy)
                charts[f"gantt_{profile}_{policy}"] = plot_gantt(
                    rep.result,
                    out / f"gantt_{profile}_{policy}.png",
                    title=(
                        f"Diagrama de Gantt — {label} | Perfil: {rep.profile}, "
                        f"semilla: {rep.seed} (Coste total: {rep.result.total_cost:.1f})"
                    ),
                )

    return charts
