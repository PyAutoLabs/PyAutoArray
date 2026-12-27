"""
Shared utilities for the direct-matplotlib plot functions.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


_FAST_PLOTS = os.environ.get("PYAUTO_FAST_PLOTS") == "1"


def subplots(*args, **kwargs):
    """Lazy wrapper around ``plt.subplots`` that defers the matplotlib import."""
    import matplotlib.pyplot as plt

    return plt.subplots(*args, **kwargs)


def get_cmap(name):
    """Lazy wrapper around ``plt.get_cmap`` that defers the matplotlib import."""
    import matplotlib.pyplot as plt

    return plt.get_cmap(name)


def tight_layout():
    """Call ``plt.tight_layout()`` unless fast-plot mode is active.

    When ``PYAUTO_FAST_PLOTS=1`` the expensive layout-optimisation pass
    is skipped.  All figure creation, data computation, and rendering
    still execute — only the final spacing adjustment is bypassed.
    """
    if _FAST_PLOTS:
        return

    import matplotlib.pyplot as plt

    plt.tight_layout()


# ---------------------------------------------------------------------------
# autoarray → numpy conversion helpers (used by high-level plot functions)
# ---------------------------------------------------------------------------


def auto_mask_edge(array) -> Optional[np.ndarray]:
    """Return the edge-pixel ``(y, x)`` coordinates of an autoarray mask.

    Used to overlay the mask boundary on ``plot_array`` images.  If *array*
    has no ``mask`` attribute, or the mask is fully unmasked, ``None`` is
    returned so no overlay is drawn.

    Parameters
    ----------
    array
        An autoarray ``Array2D`` (or any object with a ``.mask`` attribute
        that exposes ``.derive_grid.edge.array``).

    Returns
    -------
    numpy.ndarray or None
        Shape ``(N, 2)`` float array of ``(y, x)`` edge coordinates, or
        ``None`` when the array is unmasked or has no mask.
    """
    try:
        if not array.mask.is_all_false:
            return np.array(array.mask.derive_grid.edge.array)
    except AttributeError:
        pass
    return None


def zoom_array(array):
    """Crop *array* around its mask when ``zoom_around_mask`` is enabled in config.

    Reads ``visualize/general/general/zoom_around_mask`` from the autonerves
    configuration.  When the flag is ``True`` and *array* carries a non-trivial
    mask the array is cropped via ``Zoom2D`` so that downstream ``imshow``
    calls fill the axes without empty black borders.

    Parameters
    ----------
    array
        An autoarray ``Array2D`` (or any object).  Plain numpy arrays are
        returned unchanged.

    Returns
    -------
    array
        The (potentially cropped) array.  If the config flag is ``False``, or
        *array* has no mask / the mask is all-``False``, the input is returned
        unmodified.
    """
    try:
        from autonerves import conf

        zoom_around_mask = conf.instance["visualize"]["general"]["general"][
            "zoom_around_mask"
        ]
    except Exception:
        zoom_around_mask = False

    if (
        zoom_around_mask
        and hasattr(array, "mask")
        and hasattr(array.mask, "is_all_false")
        and not array.mask.is_all_false
    ):
        from autoarray.mask.derive.zoom_2d import Zoom2D

        return Zoom2D(mask=array.mask).array_2d_from(array=array, buffer=1)
    return array


def numpy_grid(grid) -> Optional[np.ndarray]:
    """Convert a grid-like object to a plain ``(N, 2)`` numpy array, or ``None``.

    Accepts autoarray ``Grid2D`` / ``Grid2DIrregular`` objects (via their
    ``.array`` attribute) as well as bare numpy arrays.  ``None`` inputs are
    passed through so callers can use this as a safe no-op.

    Parameters
    ----------
    grid
        An autoarray grid, a ``(N, 2)`` numpy array, or ``None``.

    Returns
    -------
    numpy.ndarray or None
        Plain ``(N, 2)`` float array with ``(y, x)`` columns, or ``None``.
    """
    if grid is None:
        return None
    try:
        return np.array(grid.array if hasattr(grid, "array") else grid)
    except Exception:
        return None


def numpy_lines(lines) -> Optional[List[np.ndarray]]:
    """Convert a collection of lines to a list of ``(N, 2)`` numpy arrays.

    Accepts autoarray ``Grid2DIrregular`` objects or any iterable of
    ``(N, 2)`` array-like sequences.  Each element is converted to a plain
    numpy array; elements that cannot be converted are silently skipped.

    Parameters
    ----------
    lines
        An autoarray grid collection, a list of ``(N, 2)`` arrays, or ``None``.

    Returns
    -------
    list of numpy.ndarray or None
        List of ``(N, 2)`` float arrays (``y`` column 0, ``x`` column 1), or
        ``None`` when *lines* is ``None`` or no valid lines are found.
    """
    if lines is None:
        return None
    result = []
    try:
        for line in lines:
            try:
                arr = np.array(line.array if hasattr(line, "array") else line)
                if arr.ndim == 2 and arr.shape[1] == 2:
                    result.append(arr)
            except Exception:
                pass
    except TypeError:
        pass
    return result or None


def numpy_positions(positions) -> Optional[List[np.ndarray]]:
    """Convert a positions object to a list of ``(N, 2)`` numpy arrays.

    Positions can be a single ``Grid2DIrregular`` (treated as one group),
    a plain ``(N, 2)`` array (treated as one group), or a list of such
    objects (each becomes one group, scatter-plotted in a distinct colour).

    Parameters
    ----------
    positions
        An autoarray ``Grid2DIrregular``, a ``(N, 2)`` numpy array, a list
        of the above, or ``None``.

    Returns
    -------
    list of numpy.ndarray or None
        Each element is a ``(N, 2)`` array of ``(y, x)`` coordinates
        representing one group of positions, or ``None`` when *positions*
        is ``None`` or cannot be converted.
    """
    if positions is None:
        return None
    try:
        arr = np.array(positions.array if hasattr(positions, "array") else positions)
        if arr.ndim == 2 and arr.shape[1] == 2:
            return [arr]
    except Exception:
        pass
    if isinstance(positions, list):
        result = []
        for p in positions:
            try:
                result.append(np.array(p.array if hasattr(p, "array") else p))
            except Exception:
                pass
        return result or None
    return None


def symmetric_vmin_vmax(array):
    """Return ``(-abs_max, abs_max)`` colour limits for a symmetric residual colormap.

    Computes the maximum absolute value of *array* and returns symmetric limits
    so that zero maps to the centre of the colormap.  Typically applied to
    residual maps and normalised residual maps.

    Parameters
    ----------
    array
        An autoarray ``Array2D`` (uses ``.native.array``) or a plain numpy
        array.

    Returns
    -------
    tuple of (float, float) or (None, None)
        ``(vmin, vmax)`` where ``vmin == -vmax == -abs_max``.  Returns
        ``(None, None)`` if the computation fails (e.g. all-NaN input).
    """
    try:
        arr = array.native.array if hasattr(array, "native") else np.asarray(array)
        abs_max = float(np.nanmax(np.abs(arr)))
        return -abs_max, abs_max
    except Exception:
        return None, None


def symmetric_cmap_from(array, symmetric_value=None):
    """Return a matplotlib ``Normalize`` centred on zero for a symmetric colormap.

    Parameters
    ----------
    array
        The data array (autoarray or numpy).  Used to compute ``abs_max`` when
        *symmetric_value* is not provided.
    symmetric_value
        If given, fix the half-range to this value (``vmin=-symmetric_value``,
        ``vmax=+symmetric_value``).

    stretch
        Optional positive asinh linear-width fraction of the displayed range.
        Smaller values bring up faint structure; negative values remain defined.
        Mutually exclusive with ``use_log10``. ``None`` preserves the existing
        linear/log behavior.

    stretch : float or None
        Positive asinh linear-width fraction of the displayed value range.
        Mutually exclusive with ``use_log10``. Non-finite values are ignored
        when deriving limits. ``None`` retains the existing linear/log scale.

    Returns
    -------
    matplotlib.colors.Normalize or None
    """
    import matplotlib.colors as colors

    if symmetric_value is not None:
        abs_max = float(symmetric_value)
    else:
        vmin, vmax = symmetric_vmin_vmax(array)
        if vmin is None:
            return None
        abs_max = max(abs(vmin), abs(vmax))

    return colors.Normalize(vmin=-abs_max, vmax=abs_max)


def norm_from(array=None, use_log10=False, vmin=None, vmax=None, stretch=None):
    """Build the matplotlib colour norm for *array* from flat arguments.

    The single implementation behind every colour scale the plot functions
    apply: ``plot_array``, ``plot_inversion_reconstruction`` and (by
    delegation) ``autogalaxy.util.plot_utils.norm_from``, which is what the
    ``Clicker`` / ``Scribbler`` GUIs draw with. It used to be written out once
    per call site, and the copies had diverged; the decisions taken when they
    were merged are recorded below so a future reader knows which behaviour was
    chosen deliberately.

    **1. The log floor is always the configured one.** ``visualize``'s
    ``general.general.log10_min_value`` is read (falling back to ``1.0e-4``
    when config is unavailable) and the values are clipped to it before
    ``vmax`` is derived. ``plot_inversion_reconstruction`` previously hardcoded
    ``1.0e-4`` and never clipped, so a user who changed the configured floor
    had it honoured on array plots and silently ignored on inversion plots.
    That was a behaviour bug, and honouring config here is the fix.

    **2. What *array* means is the caller's choice.** It is "the values being
    coloured" — the image for ``plot_array``, the reconstruction's
    ``pixel_values`` for ``plot_inversion_reconstruction``. The two call sites
    genuinely colour different data, so this is not a divergence to reconcile.
    ``array=None`` (an inversion with no pixel values) falls through to the
    same widened-``vmin`` fallback as an all-``NaN`` array.

    **3. A degenerate range is widened however it arose.** ``vmax <= vmin``
    makes a ``LogNorm`` unusable whether the pair was derived or passed in
    explicitly, so the widening is applied unconditionally.
    ``plot_inversion_reconstruction`` previously guarded only its derived
    branch, leaving an explicitly-passed degenerate pair to reach matplotlib.

    Parameters
    ----------
    array
        The values being coloured. Read for log or asinh scaling when limits
        are omitted; ``None`` is accepted and takes a finite fallback.
    use_log10
        When ``True`` a ``LogNorm`` is returned, floored at the configured
        ``log10_min_value``.
    vmin, vmax
        Explicit colour-scale limits. When both are ``None`` and *use_log10* is
        ``False``, ``None`` is returned and matplotlib applies its own default.

    Returns
    -------
    matplotlib.colors.Normalize or None
    """
    if stretch is not None:
        if use_log10:
            raise ValueError("stretch and use_log10 are mutually exclusive")
        if not np.isfinite(stretch) or stretch <= 0:
            raise ValueError("stretch must be a finite positive fraction")
        from matplotlib.colors import AsinhNorm

        values = np.ma.masked_invalid(np.ma.asarray(array, dtype=float)).compressed() if array is not None else np.array([])
        lo = float(vmin) if vmin is not None else (float(values.min()) if values.size else 0.0)
        hi = float(vmax) if vmax is not None else (float(values.max()) if values.size else 1.0)
        if not np.isfinite(lo) or not np.isfinite(hi):
            raise ValueError("asinh colour limits must be finite")
        if hi <= lo:
            hi = lo + max(abs(lo) * 0.01, 1e-6)
        return AsinhNorm(linear_width=stretch * (hi - lo), vmin=lo, vmax=hi)

    if use_log10:
        log10_min = _conf_log10_min_value()

        vmin_log = vmin if (vmin is not None and np.isfinite(vmin)) else log10_min

        if vmax is not None and np.isfinite(vmax):
            vmax_log = vmax
        elif array is None:
            vmax_log = np.nan
        else:
            with np.errstate(all="ignore"):
                vmax_log = np.nanmax(np.clip(array, log10_min, None))

        if not np.isfinite(vmax_log) or vmax_log <= vmin_log:
            vmax_log = vmin_log * 10.0

        from matplotlib.colors import LogNorm

        return LogNorm(vmin=vmin_log, vmax=vmax_log)

    if vmin is not None or vmax is not None:
        from matplotlib.colors import Normalize

        return Normalize(vmin=vmin, vmax=vmax)

    return None


def set_with_color_values(ax, cmap, color_values, norm=None):
    """Attach a colorbar to *ax* driven by *color_values* rather than a plotted artist.

    Useful for Delaunay mapper visualisation where ``ax.tripcolor`` already draws
    the mesh but we need a separate colorbar tied to specific solution values.

    Parameters
    ----------
    ax
        The matplotlib axes to attach the colorbar to.
    cmap
        A matplotlib colormap name or object.
    color_values
        The 1-D array of values that define the colorbar range.
    norm
        A ``matplotlib.colors.Normalize`` instance.  If ``None`` a default
        ``Normalize(vmin, vmax)`` is created from *color_values*.
    """
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    if norm is None:
        arr = np.asarray(color_values)
        norm = mcolors.Normalize(vmin=float(np.nanmin(arr)), vmax=float(np.nanmax(arr)))

    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(color_values)
    return _apply_colorbar(mappable, ax)


def _output_mode_save(fig, filename):
    import matplotlib.pyplot as plt

    """If ``PYAUTO_OUTPUT_MODE=1``, save *fig* to a numbered file in
    ``./output_mode/<script_name>/`` and return ``True``.  Otherwise return
    ``False`` so the caller can proceed with normal saving.

    The counter is stored as a function attribute to avoid a global variable.
    """
    if os.environ.get("PYAUTO_OUTPUT_MODE") != "1":
        return False

    import sys

    script_name = Path(sys.argv[0]).stem
    output_path = str(Path(os.getcwd()) / "output_mode" / script_name)
    os.makedirs(output_path, exist_ok=True)

    count = getattr(_output_mode_save, "_count", -1) + 1
    _output_mode_save._count = count

    try:
        fig.savefig(
            str(Path(output_path) / f"{count}_{filename}.png"),
            dpi=150,
            bbox_inches="tight",
            pad_inches=0.1,
        )
    except Exception as exc:
        logger.warning(f"output_mode: could not save {count}_{filename}.png: {exc}")

    plt.close(fig)
    return True


def subplot_save(fig, output_path, output_filename, output_format=None):
    """Save a subplot figure to disk, or display it, then close it.

    All ``subplot_*`` functions call this as their final step.  When
    *output_format* is ``"show"`` (the config default) or *output_path*
    is empty, ``plt.show()`` is called; otherwise the figure is written to
    ``<output_path>/<output_filename>.<output_format>``.
    ``plt.close(fig)`` is always called to release memory.

    Parameters
    ----------
    fig
        The matplotlib ``Figure`` to save or show.
    output_path
        Directory to write the file.  Creates the directory if needed.
        ``None`` or an empty string causes ``plt.show()`` to be called.
    output_filename
        Base file name without extension.
    output_format
        File format string, e.g. ``"png"`` or ``"pdf"``.  ``"show"``
        displays the figure interactively.  ``None`` reads from config.
    """
    import matplotlib.pyplot as plt

    if output_format is None:
        output_format = _conf_output_format()

    if _output_mode_save(fig, output_filename):
        return

    if _FAST_PLOTS:
        plt.close(fig)
        return

    if output_format == "show" or not output_path:
        plt.show()
    else:
        os.makedirs(output_path, exist_ok=True)
        try:
            fig.savefig(
                str(Path(output_path) / f"{output_filename}.{output_format}"),
                bbox_inches="tight",
                pad_inches=0.1,
            )
        except Exception as exc:
            logger.warning(
                f"subplot_save: could not save {output_filename}.{output_format}: {exc}"
            )
    plt.close(fig)


def conf_mat_plot_fontsize(section: str, default: int) -> int:
    """Read a font size from the ``mat_plot`` section of ``visualize/general.yaml``.

    Parameters
    ----------
    section
        Sub-key inside ``mat_plot``, e.g. ``"title"``, ``"xlabel"``,
        ``"ylabel"``, ``"xticks"``, or ``"yticks"``.
    default
        Value returned when the config key is absent or unreadable.

    Returns
    -------
    int
        The configured font size.
    """
    try:
        from autonerves import conf

        return int(
            conf.instance["visualize"]["general"]["mat_plot"][section]["fontsize"]
        )
    except Exception:
        return default


def _parse_figsize(raw) -> Tuple[int, int]:
    """Convert *raw* (a tuple/list or a string like ``"(7, 7)"``) to a 2-tuple."""
    if isinstance(raw, (tuple, list)):
        return tuple(raw)
    import ast

    return tuple(ast.literal_eval(str(raw)))


def conf_figsize(context: str = "figures") -> Tuple[int, int]:
    """
    Read figsize from ``visualize/general.yaml`` for the given context.

    For single-panel figures the value is taken from
    ``mat_plot/figure/figsize``; the *context* argument is kept for
    backward compatibility with subplot callers that pass ``"subplots"``.

    Parameters
    ----------
    context
        ``"figures"`` (single-panel) or ``"subplots"`` (multi-panel).
    """
    try:
        from autonerves import conf

        if context == "figures":
            raw = conf.instance["visualize"]["general"]["mat_plot"]["figure"]["figsize"]
            return _parse_figsize(raw)
        return tuple(conf.instance["visualize"]["general"][context]["figsize"])
    except Exception:
        return (7, 7) if context == "figures" else (19, 16)


def conf_subplot_figsize(rows: int, cols: int) -> Tuple[int, int]:
    """Compute figsize for a subplot grid from config.

    Reads ``mat_plot/figure/subplot_shape_to_figsize_factor`` from
    ``visualize/general.yaml`` (default ``(6, 6)``) and returns
    ``(cols * fx, rows * fy)``.
    """
    try:
        from autonerves import conf

        raw = conf.instance["visualize"]["general"]["mat_plot"]["figure"][
            "subplot_shape_to_figsize_factor"
        ]
        fx, fy = _parse_figsize(raw)
    except Exception:
        fx, fy = 6, 6
    return (cols * fx, rows * fy)


def apply_labels(
    ax,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    is_subplot: bool = False,
) -> None:
    """Apply title, axis labels, and tick font sizes to *ax* from config.

    Reads font sizes from the ``mat_plot`` section of
    ``visualize/general.yaml``.  When *is_subplot* is ``True``, reads
    ``*_subplot`` keys (defaulting to the single-figure values / 10 for ticks).
    """
    if is_subplot:
        title_fs = conf_mat_plot_fontsize("title_subplot", default=20)
        xlabel_fs = conf_mat_plot_fontsize(
            "xlabel_subplot", default=conf_mat_plot_fontsize("xlabel", default=14)
        )
        ylabel_fs = conf_mat_plot_fontsize(
            "ylabel_subplot", default=conf_mat_plot_fontsize("ylabel", default=14)
        )
        xticks_fs = conf_mat_plot_fontsize("xticks_subplot", default=18)
        yticks_fs = conf_mat_plot_fontsize("yticks_subplot", default=18)
    else:
        title_fs = conf_mat_plot_fontsize("title", default=24)
        xlabel_fs = conf_mat_plot_fontsize("xlabel", default=14)
        ylabel_fs = conf_mat_plot_fontsize("ylabel", default=14)
        xticks_fs = conf_mat_plot_fontsize("xticks", default=12)
        yticks_fs = conf_mat_plot_fontsize("yticks", default=12)

    ax.set_title(title, fontsize=title_fs)
    ax.set_xlabel(xlabel, fontsize=xlabel_fs)
    ax.set_ylabel(ylabel, fontsize=ylabel_fs)
    ax.tick_params(axis="x", labelsize=xticks_fs)
    ax.tick_params(axis="y", labelsize=yticks_fs, labelrotation=90)


def save_figure(
    fig,
    path: str,
    filename: str,
    format: str = None,
    dpi: Optional[int] = None,
) -> None:
    """
    Save *fig* to ``<path>/<filename>.<format>`` then close it.

    If *format* is ``"show"`` (the config default) or *path* is empty/``None``,
    ``plt.show()`` is called instead of saving.
    After either action ``plt.close(fig)`` is always called to free memory.

    For FITS output use ``fits_array`` (in ``autogalaxy.plot``) instead.

    Parameters
    ----------
    fig
        The matplotlib figure to save.
    path
        Directory where the file is written.  Created if it does not exist.
    filename
        File name without extension.
    format
        File format(s) passed to ``fig.savefig``.  Either a single string
        (e.g. ``"png"``) or a list/tuple of strings (e.g. ``["png", "pdf"]``)
        to save in multiple formats in one call.  ``"show"`` displays the
        figure interactively.  ``None`` reads the default from config.
    dpi
        Resolution in dots per inch.
    """
    import matplotlib.pyplot as plt

    if format is None:
        format = _conf_output_format()

    if dpi is None:
        from autonerves import conf

        dpi = int(conf.instance["visualize"]["general"]["general"]["dpi"])

    if _output_mode_save(fig, filename):
        return

    if _FAST_PLOTS:
        plt.close(fig)
        return

    formats = format if isinstance(format, (list, tuple)) else [format]

    if all(f == "show" for f in formats) or not path:
        plt.show()
    else:
        os.makedirs(path, exist_ok=True)
        for fmt in formats:
            if fmt == "show":
                continue
            try:
                fig.savefig(
                    str(Path(path) / f"{filename}.{fmt}"),
                    dpi=dpi,
                    bbox_inches="tight",
                    pad_inches=0.1,
                )
            except Exception as exc:
                logger.warning(f"save_figure: could not save {filename}.{fmt}: {exc}")

    plt.close(fig)


def plot_visibilities_1d(vis, ax, title: str = "") -> None:
    """Plot the real and imaginary components of a visibilities array as 1D line plots.

    Draws two overlapping lines — one for the real part and one for the
    imaginary part — with a legend.  Used by interferometer subplot functions
    to visualise raw or residual visibilities.

    Parameters
    ----------
    vis
        A ``Visibilities`` autoarray object (accessed via ``.slim``) or any
        array-like that can be cast to a complex numpy array.
    ax
        Matplotlib ``Axes`` to draw onto.
    title
        Axes title string.
    """
    try:
        y = np.array(vis.slim if hasattr(vis, "slim") else vis)
    except Exception:
        y = np.asarray(vis)
    ax.plot(y.real, label="Real", alpha=0.7)
    ax.plot(y.imag, label="Imaginary", alpha=0.7)
    ax.set_title(title)
    ax.legend(fontsize=8)


def _conf_colorbar(key: str, default):
    try:
        from autonerves import conf

        return conf.instance["visualize"]["general"]["colorbar"][key]
    except Exception:
        return default


def _colorbar_tick_values(norm) -> Optional[List[float]]:
    """Return [min, mid, max] tick positions from *norm*, with mid in log-space for LogNorm."""
    if norm is None or norm.vmin is None or norm.vmax is None:
        return None
    import matplotlib.colors as mcolors

    lo, hi = float(norm.vmin), float(norm.vmax)
    if isinstance(norm, (mcolors.LogNorm, mcolors.AsinhNorm)):
        mid = float(norm.inverse(0.5))
    else:
        mid = (lo + hi) / 2.0
    return [lo, mid, hi]


_SUPERSCRIPT_DIGITS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _to_scientific(v: float) -> Optional[str]:
    """Convert *v* to Unicode scientific notation (e.g. ``4.3×10⁴``).

    Returns ``None`` when ``f"{v:.2g}"`` does not produce an exponent (unusual
    edge case for certain values near the g-format threshold).
    """
    s = f"{v:.2g}"
    if "e" not in s:
        return None
    mantissa, exp = s.split("e")
    sign = "-" if exp.startswith("-") else ""
    exp_num = exp.lstrip("+-").lstrip("0") or "0"
    superscript = f"{sign}{exp_num}".translate(_SUPERSCRIPT_DIGITS)
    return f"{mantissa}×10{superscript}"


def _fmt_tick(v: float) -> str:
    """Format a single tick value compactly.

    Values with 5 or more digits (abs(v) >= 10000) or very small values
    (abs(v) < 0.001) are rendered as compact scientific notation using
    Unicode superscripts, e.g. ``4.3×10⁴`` or ``1.2×10⁻⁵``.  This avoids
    LaTeX expansion that would overflow the colorbar width.  Values in
    between are rendered with ``:.2f``.
    """
    abs_v = abs(v)
    if abs_v != 0 and (abs_v >= 10000 or abs_v < 0.001):
        sci = _to_scientific(v)
        return sci if sci is not None else f"{v:.2g}"
    return f"{v:.2f}"


_INTERFEROMETER_CB_UNIT_DEFAULTS = {
    "cb_unit_interferometer_dirty": r"$\,\,\mathrm{Jy}\,\mathrm{beam^{-1}}$",
    "cb_unit_interferometer_image": r"$\,\,\mathrm{Jy}\,\mathrm{pix^{-1}}$",
}


def _interferometer_cb_unit(key: str) -> str:
    try:
        from autonerves import conf

        return conf.instance["visualize"]["general"]["units"][key]
    except Exception:
        return _INTERFEROMETER_CB_UNIT_DEFAULTS[key]


def cb_unit_interferometer_dirty() -> str:
    """
    The colorbar unit of an interferometer dirty image (naturally weighted and normalised, so Jy per
    synthesised beam), read from ``visualize/general.yaml`` ``units: cb_unit_interferometer_dirty``.

    Interferometer data are in Jy, so their plots pass this (or ``cb_unit_interferometer_image``) as
    ``cb_unit`` instead of the global imaging ``cb_unit`` (e-/s by default).
    """
    return _interferometer_cb_unit("cb_unit_interferometer_dirty")


def cb_unit_interferometer_image() -> str:
    """
    The colorbar unit of a real-space model image of an interferometer fit (Jy per pixel), read from
    ``visualize/general.yaml`` ``units: cb_unit_interferometer_image``.
    """
    return _interferometer_cb_unit("cb_unit_interferometer_image")


def _colorbar_tick_labels(
    tick_values: List[float], cb_unit: Optional[str] = None
) -> List[str]:
    """Format tick values, appending *cb_unit* to the middle label.

    All three labels use a consistent notation style: if any tick is rendered
    in scientific notation (``×10ⁿ``), every non-zero tick is forced through
    the same format.  This prevents the central tick from showing e.g.
    ``-5000.00`` when the outer ticks show ``-2×10⁴`` / ``1.5×10⁴`` because
    the midpoint happens to fall below the per-value threshold.

    If *cb_unit* is ``None`` the unit is read from config; pass ``""`` for
    unitless panels.
    """
    if cb_unit is None:
        try:
            from autonerves import conf

            cb_unit = conf.instance["visualize"]["general"]["units"]["cb_unit"]
        except Exception:
            cb_unit = ""
    labels = [_fmt_tick(v) for v in tick_values]
    mid = len(labels) // 2

    # Enforce consistent notation: if any label uses ×10, convert all others.
    if any("×10" in lbl for lbl in labels):
        for i, (lbl, v) in enumerate(zip(labels, tick_values)):
            if "×10" not in lbl:
                if v == 0:
                    labels[i] = "0"
                else:
                    sci = _to_scientific(v)
                    if sci is not None:
                        labels[i] = sci

    labels[mid] = f"{labels[mid]}{cb_unit}"
    return labels


def _apply_colorbar(
    mappable,
    ax,
    cb_unit: Optional[str] = None,
    is_subplot: bool = False,
) -> None:
    """Create a colorbar with 3 ticks (min/mid/max), unit on middle label, config styling.

    Parameters
    ----------
    cb_unit
        Override the unit string on the middle tick.  Pass ``""`` for unitless panels.
        ``None`` reads the unit from config.
    is_subplot
        When ``True`` uses ``labelsize_subplot`` from config (default 16) instead of
        the single-figure ``labelsize`` (default 16).
    """
    import matplotlib.pyplot as plt

    tick_values = _colorbar_tick_values(getattr(mappable, "norm", None))

    cb = plt.colorbar(
        mappable,
        ax=ax,
        fraction=float(_conf_colorbar("fraction", 0.047)),
        pad=float(_conf_colorbar("pad", 0.01)),
        ticks=tick_values,
    )
    labelsize_key = "labelsize_subplot" if is_subplot else "labelsize"
    labelsize = float(_conf_colorbar(labelsize_key, 16))
    labelrotation = float(_conf_colorbar("labelrotation", 90))
    if tick_values is not None:
        cb.ax.set_yticklabels(
            _colorbar_tick_labels(tick_values, cb_unit=cb_unit),
            va="center",
            fontsize=labelsize,
        )
    # tick_params stores the setting for ticks created during draw;
    # axis='y' is explicit since colorbars are vertical.
    cb.ax.tick_params(axis="y", labelsize=labelsize, labelrotation=labelrotation)
    # Also drive it through the yaxis object directly so it survives
    # any internal colorbar redraw that recreates tick Text objects.
    cb.ax.yaxis.set_tick_params(labelsize=labelsize, labelrotation=labelrotation)


def _apply_contours(
    ax,
    array: np.ndarray,
    extent,
    use_log10: bool = False,
    n: Optional[int] = None,
    origin_imshow: Optional[str] = None,
) -> None:
    """Draw contour lines over a 2D image panel.

    For log10 plots contours are drawn automatically with log-spaced levels.
    For linear plots contours are only drawn when *n* is given explicitly.

    Level count and label visibility are read from the ``contour`` section of
    ``visualize/general.yaml`` (keys ``total_contours`` and
    ``include_values``).  The *n* argument overrides ``total_contours`` when
    provided.

    Parameters
    ----------
    ax
        The axes to draw on.
    array
        2D numpy array of the plotted data (after any clipping/normalisation).
    extent
        ``[xmin, xmax, ymin, ymax]`` passed to ``ax.contour``.
    use_log10
        When ``True`` levels are log-spaced between the positive minimum and
        maximum of *array*.
    n
        Explicit number of contour levels (overrides config).  When ``None``
        the config value is used.
    origin_imshow
        The ``origin`` the panel's raster is drawn with (``"upper"`` or
        ``"lower"``).  When ``None`` the config value is used.
    """
    try:
        from autonerves import conf

        _c = conf.instance["visualize"]["general"]["contour"]
        total = int(n if n is not None else _c.get("total_contours", 10))
        include_values = bool(_c.get("include_values", True))
    except Exception:
        total = int(n) if n is not None else 10
        include_values = True

    try:
        if use_log10:
            try:
                from autonerves import conf

                log10_min = float(
                    conf.instance["visualize"]["general"]["general"]["log10_min_value"]
                )
            except Exception:
                log10_min = 1.0e-4

            positive = array[array > 0]
            if positive.size == 0:
                return
            min_value = float(np.nanmin(positive))
            if min_value < log10_min:
                min_value = log10_min
            levels = np.logspace(
                np.log10(min_value),
                np.log10(float(np.nanmax(array))),
                total,
            )
        else:
            levels = np.linspace(
                float(np.nanmin(array)), float(np.nanmax(array)), total
            )

        # Build explicit coordinate grids so the contours align with imshow.
        # With origin="upper" row 0 maps to ymax (Y decreases across rows);
        # with origin="lower" row 0 maps to ymin (Y increases across rows).
        ny, nx = array.shape[:2]
        if extent is not None:
            origin = (
                _conf_imshow_origin() if origin_imshow is None else origin_imshow
            )
            xs = np.linspace(extent[0], extent[1], nx)
            if origin == "upper":
                ys = np.linspace(extent[3], extent[2], ny)  # ymax → ymin
            else:
                ys = np.linspace(extent[2], extent[3], ny)  # ymin → ymax
            X, Y = np.meshgrid(xs, ys)
            cs = ax.contour(X, Y, array, levels=levels, colors="k", alpha=0.5)
        else:
            cs = ax.contour(array, levels=levels, colors="k", alpha=0.5)

        if include_values:
            try:
                cs.clabel(levels=levels, inline=True, fontsize=10, fmt="%.2g")
            except (ValueError, IndexError):
                pass
    except Exception:
        pass


def hide_unused_axes(axes) -> None:
    """Turn off any axes in the flattened *axes* array that have no plotted data."""
    for ax in axes:
        if not ax.has_data():
            ax.axis("off")


#: Config key holding the default colormap, quoted in error messages.
_COLORMAP_CONF_KEY = "visualize/general.yaml -> colormap"


def _default_colormap() -> str:
    """Return the default colormap name for 2D figures.

    The name is read from the ``colormap`` key of ``visualize/general.yaml``.
    The two failure modes are deliberately kept apart:

    - **No config at all** (``autonerves`` not installed, or no ``colormap``
      key on the config path — e.g. a bare install with no workspace) falls
      back quietly to the bundled ``"autoarray"`` colormap.  Nothing is
      misconfigured, so nothing is said.
    - **A config value that matplotlib does not recognise** raises
      ``ValueError``.  A typo'd colormap name used to revert silently to
      ``"autoarray"``, so the user never learned their setting was ignored.

    Returns
    -------
    str
        A colormap name matplotlib can resolve — either ``"autoarray"`` (the
        bundled colormap, registered here on first use) or a matplotlib name.

    Raises
    ------
    ValueError
        If the ``colormap`` config key is set to something that is not a
        registered matplotlib colormap.
    """
    try:
        from autonerves import conf
        from autonerves.exc import ConfigException
    except ImportError:
        name = "autoarray"
    else:
        try:
            name = conf.instance["visualize"]["general"]["colormap"]
        except (KeyError, ConfigException):
            name = "autoarray"

    if name == "autoarray":
        from autoarray.plot.segmentdata import register

        register()
        return name

    _validate_colormap(name)

    return name


def _validate_colormap(name) -> None:
    """Raise ``ValueError`` unless *name* is a colormap matplotlib knows about.

    Parameters
    ----------
    name
        The colormap name read from config (or passed by the user).

    Raises
    ------
    ValueError
        If *name* is not a string, or is not a registered matplotlib colormap.
    """
    import matplotlib

    if isinstance(name, str) and name in matplotlib.colormaps:
        return

    raise ValueError(
        f"Unknown colormap {name!r}.\n\n"
        f"The config key `{_COLORMAP_CONF_KEY}` is set to {name!r}, which is "
        f"not a colormap matplotlib recognises, so no figure can be drawn "
        f"with it.\n\n"
        f"Use either `autoarray` (the colormap bundled with PyAutoArray) or "
        f"any matplotlib colormap name, for example `magma`, `viridis`, "
        f"`inferno`, `plasma` or `jet`.\n"
        f"The full list is `list(matplotlib.colormaps)`."
    )


def _conf_imshow_origin() -> str:
    """Return the imshow origin from config (``"upper"`` or ``"lower"``).

    An absent config falls back quietly to ``"upper"``; a value matplotlib's
    ``imshow`` would reject raises ``ValueError`` rather than being silently
    swapped for the default (same contract as :func:`_default_colormap`).
    """
    try:
        from autonerves import conf
        from autonerves.exc import ConfigException
    except ImportError:
        return "upper"

    try:
        origin = conf.instance["visualize"]["general"]["general"]["imshow_origin"]
    except (KeyError, ConfigException):
        return "upper"

    if origin not in ("upper", "lower"):
        raise ValueError(
            f"Invalid imshow origin {origin!r}.\n\n"
            f"The config key `visualize/general.yaml -> general -> "
            f"imshow_origin` must be either `upper` or `lower`."
        )

    return origin


def _overlay_yx_for_origin(yx, extent, origin_imshow):
    """
    Map ``(y, x)`` overlay coordinates so they stay registered to an ``imshow``
    raster drawn with ``origin=origin_imshow`` over ``extent``.

    PyAutoArray stores native arrays with row 0 at ``ymax``, which is exactly
    what ``imshow(origin="upper")`` renders, so under ``"upper"`` the input is
    returned unchanged. Under ``"lower"`` matplotlib draws row 0 at ``ymin``,
    reflecting the raster about the extent's y midpoint; overlays given in data
    ``(y, x)`` coordinates are reflected the same way
    (``y -> ymin + ymax - y``) so that they sit on the pixels they describe.

    This is a display-only reflection: the internal y convention of the data
    structures is unchanged, and nothing outside the drawn figure is affected.

    Parameters
    ----------
    yx
        Array of shape ``(..., 2+)`` whose column 0 is ``y`` and column 1 is
        ``x`` (extra trailing columns are carried through untouched). ``None``
        passes straight through.
    extent
        ``(xmin, xmax, ymin, ymax)`` of the raster the overlay is drawn on.
        ``None`` means no reflection can be defined and the input is returned
        unchanged.
    origin_imshow
        The ``origin`` passed to ``imshow`` (``"upper"`` or ``"lower"``).
    """
    if yx is None or extent is None or origin_imshow != "lower":
        return yx

    yx = np.array(yx, dtype=float)
    yx[..., 0] = extent[2] + extent[3] - yx[..., 0]
    return yx


NORTH_ARROW_GID = "north_arrow"


def _conf_north_arrow() -> bool:
    """Return the ``general.north_arrow`` switch from config (``True`` when the key is absent)."""
    try:
        from autonerves import conf
        from autonerves.exc import ConfigException
    except ImportError:
        return True

    try:
        return bool(conf.instance["visualize"]["general"]["general"]["north_arrow"])
    except (KeyError, ConfigException):
        return True


def draw_north_arrow(
    ax,
    extent,
    origin_imshow: str = "upper",
    color: str = "w",
    outline_color: str = "k",
) -> None:
    """
    Draw a compass, a north (N) and an east (E) arrow, inset from a corner of a north-up image.

    The image is in the north-up sky frame (``sky_frame == "north_up"``): +y is north and +x is west, so east
    is -x. Both arrows start at a point inset from the bottom-right corner of ``extent``; N points to +y and E
    to -x. Their coordinates go through :func:`_overlay_yx_for_origin`, so under ``imshow_origin: lower`` the
    compass is reflected with the raster and N still points at the north edge of the image.

    Every artist is tagged ``gid="north_arrow"`` (``NORTH_ARROW_GID``) so tests and callers can find it.

    Parameters
    ----------
    ax
        The matplotlib ``Axes`` the image is drawn on.
    extent
        ``(xmin, xmax, ymin, ymax)`` of the image in data coordinates.
    origin_imshow
        The ``origin`` passed to ``imshow`` (``"upper"`` or ``"lower"``).
    color
        The matplotlib colour of the arrows and their labels. The default white is for images; on a panel with a
        white background pass ``color="k", outline_color="w"``.
    outline_color
        The matplotlib colour of the thin outline around the arrows and labels, which should contrast with
        ``color``.
    """
    import matplotlib.patheffects as path_effects

    xmin, xmax, ymin, ymax = extent
    size = min(abs(xmax - xmin), abs(ymax - ymin))
    if size <= 0:
        return

    length = 0.18 * size
    inset = 0.08 * size

    anchor = np.array([ymin + inset, xmax - inset])
    north_tip = anchor + np.array([length, 0.0])
    east_tip = anchor + np.array([0.0, -length])
    north_label = anchor + np.array([1.3 * length, 0.0])
    east_label = anchor + np.array([0.0, -1.3 * length])

    points = _overlay_yx_for_origin(
        np.array([anchor, north_tip, east_tip, north_label, east_label]),
        extent,
        origin_imshow,
    )
    anchor, north_tip, east_tip, north_label, east_label = points

    outline = [path_effects.withStroke(linewidth=2.5, foreground=outline_color)]

    for tip, label_yx, label in (
        (north_tip, north_label, "N"),
        (east_tip, east_label, "E"),
    ):
        arrow = ax.annotate(
            "",
            xy=(tip[1], tip[0]),
            xytext=(anchor[1], anchor[0]),
            xycoords="data",
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                linewidth=1.5,
                mutation_scale=12,
                path_effects=outline,
            ),
            zorder=7,
        )
        arrow.set_gid(NORTH_ARROW_GID)
        text = ax.text(
            label_yx[1],
            label_yx[0],
            label,
            color=color,
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            path_effects=outline,
            zorder=7,
        )
        text.set_gid(NORTH_ARROW_GID)


GRID_TRANSFORM_GID = "grid_transform"


def _grid_transform_values_from(dataset_model):
    """
    The ``(y, x)`` shift in arc seconds and the anticlockwise turn in degrees (from -180 to 180) of the model on an
    image whose fit has this ``dataset_model``, the axis it is flipped along (``None`` if it is not) and the words for its
    scaling (``None`` if it is not scaled): what ``draw_grid_transform`` draws.

    The fit evaluates the model at ``p_ref = R(theta) (p - o)`` for a pixel at ``p``, where ``o`` is ``grid_offset`` and
    ``R(theta)`` turns anticlockwise by ``theta = grid_rotation_angle`` (see ``DatasetModel``). A point of the model at
    ``p_ref`` is therefore drawn at ``p = o + R(-theta) p_ref``: the model is shifted by ``+grid_offset`` and turned by
    ``-grid_rotation_angle``, which is clockwise for a positive angle.

    A ``grid_linear_map`` ``L`` (e.g. of ``DatasetModel.from_wcs``) is part of the map, ``p_ref = R(theta) L (p - o)``.
    The turn is then that of the rotation nearest to the inverse of ``R(theta) L``. The rest of it is put in words:

    - **A flip**, which a dataset whose FITS rows were not reversed on load has: the model is flipped up-down or
      left-right, whichever leaves the smaller turn, and then turned.
    - **A scale or shear** of the model, given as the factor its lengths change by, or the smallest and the largest
      if this depends on the direction. Factors within 0.001 of 1, which cannot be seen, are left out.

    A turn of the map below 0.001 radians (0.06 degrees) is left out for the same reason, unless there is also a
    ``grid_rotation_angle``.
    """
    shift = np.array([float(value) for value in dataset_model.grid_offset])
    turn = -float(dataset_model.grid_rotation_angle)
    flip, scale = None, None

    if dataset_model.grid_linear_map is not None:
        # R(theta) L in (x, y) order. Reversing the order of both axes of the (y, x) matrix L does this.
        cos, sin = np.cos(np.deg2rad(-turn)), np.sin(np.deg2rad(-turn))
        linear_map = np.asarray(dataset_model.grid_linear_map, dtype=float)
        matrix = np.array([[cos, -sin], [sin, cos]]) @ linear_map[::-1, ::-1]
        (a, b), (c, d) = matrix

        # Every 2x2 matrix is a rotation by one angle times `similar`, plus a reflection times `mirrored`.
        similar = 0.5 * np.hypot(a + d, c - b)
        mirrored = 0.5 * np.hypot(a - d, b + c)

        if similar >= mirrored:
            turn = -np.rad2deg(np.arctan2(c - b, a + d))
        else:
            # The reflection is an up-down flip and then this turn, and is its own inverse.
            turn = np.rad2deg(np.arctan2(b + c, a - d))
            if abs(turn) <= 90.0:
                flip = "up-down"
            else:
                flip = "left-right"
                turn += 180.0

        # The lengths of the model change by the inverse of the singular values of the matrix.
        factors = 1.0 / np.array([similar + mirrored, abs(similar - mirrored)])

        if np.any(np.abs(factors - 1.0) > 1.0e-3):
            smallest, largest = factors
            if largest - smallest <= 1.0e-3:
                scale = f"scaled by {smallest:.4g}"
            else:
                scale = f"stretched {smallest:.4g} to {largest:.4g}"

        # The WCS of an exposure which is not rolled still gives a turn, of 1.0e-4 to 1.0e-2 degrees. One that moves
        # nothing by more than 0.001 of its distance from the centre cannot be seen. If a rotation was set or fitted, only
        # rounding error is left out.
        turn = 180.0 - (180.0 - turn) % 360.0
        smallest_turn = (
            1.0e-8 if dataset_model.grid_rotation_angle else np.rad2deg(1.0e-3)
        )
        if abs(turn) < smallest_turn:
            turn = 0.0

    # Adding 0.0 makes a negative zero positive.
    return shift + 0.0, 180.0 - (180.0 - turn) % 360.0 + 0.0, flip, scale


def draw_grid_transform(ax, extent, dataset_model, origin_imshow: str = "upper") -> None:
    """
    Draw how far the model is shifted and turned on the image of a dataset by the ``grid_offset`` and
    ``grid_rotation_angle`` of a fit's ``dataset_model``, in the top corners of the image.

    - **Shift** (top left): an arrow pointing the way the model moves on the image, relative to where it would be drawn
      without the ``dataset_model``, and its (y, x) in arc seconds. This is ``+grid_offset``: a galaxy with a ``centre``
      of (0.0, 0.0) is drawn at ``grid_offset``.
    - **Rotation** (top right): a dashed line, a solid line turned from it the way the model turns on the image, an arrow
      between them, and the angle. A positive ``grid_rotation_angle`` turns the model clockwise, because the fit turns
      the dataset's coordinates anticlockwise.

    See ``_grid_transform_values_from`` for the signs. The rotation includes that of a ``grid_linear_map``. If the map
    also flips, scales or shears the model, the label says so.

    Offsets and rotations are often too small to see at their true size. An arrow which would be shorter than 0.06 of
    the image or longer than 0.18 of it is drawn with a length of 0.12, and an angle below 20 degrees is drawn as 30
    degrees. The label then says "not to scale". It always gives the true value.

    A shift or rotation of zero is not drawn, so nothing is drawn for the default ``DatasetModel``. Under
    ``imshow_origin: lower`` the raster is reflected, and so are the marks: they, and the word "clockwise" or
    "anticlockwise", always show the way the model moves in the figure. Every artist is tagged ``gid="grid_transform"`` (``GRID_TRANSFORM_GID``).

    Parameters
    ----------
    ax
        The matplotlib ``Axes`` the image is drawn on.
    extent
        ``(xmin, xmax, ymin, ymax)`` of the image in data coordinates.
    dataset_model
        The ``DatasetModel`` of the fit.
    origin_imshow
        The ``origin`` passed to ``imshow`` (``"upper"`` or ``"lower"``).
    """
    import matplotlib.patheffects as path_effects

    shift, turn, flip, scale = _grid_transform_values_from(dataset_model)
    size = min(abs(extent[1] - extent[0]), abs(extent[3] - extent[2]))

    if size <= 0 or not (np.any(shift) or turn or flip or scale):
        return

    xmin, xmax, _, ymax = extent
    reflected = origin_imshow == "lower"

    def _draw_line(points, arrow=False, **kwargs):
        style = dict(color="w", linewidth=1.8, path_effects=outline, zorder=7, **kwargs)
        if arrow:
            artist = ax.annotate(
                "",
                xy=points[1],
                xytext=points[0],
                arrowprops=dict(
                    arrowstyle="-|>", mutation_scale=14, shrinkA=0, shrinkB=0, **style
                ),
            )
        else:
            (artist,) = ax.plot(*np.transpose(points), **style)
        artist.set_gid(GRID_TRANSFORM_GID)

    def _draw_label(lines, x, ha):
        ax.text(
            x,
            ymax - 0.02 * size,
            "\n".join(lines),
            color="w",
            ha=ha,
            va="top",
            fontsize=fontsize,
            fontweight="bold",
            linespacing=1.15,
            path_effects=outline,
            zorder=7,
        ).set_gid(GRID_TRANSFORM_GID)

    outline = [path_effects.withStroke(linewidth=3.0, foreground="k")]

    # Both labels fit side by side in a panel of any size.
    width = ax.get_position().width * ax.get_figure().get_figwidth() * 72.0
    fontsize = float(np.clip(0.03 * width, 5.0, 14.0))

    if np.any(shift):
        # The way the arrow points in the figure, as (x, y).
        arrow = np.array([shift[1], -shift[0] if reflected else shift[0]])
        length = np.hypot(*arrow)
        to_scale = 0.06 * size <= length <= 0.18 * size
        if not to_scale:
            arrow = arrow * (0.12 * size / length)

        centre = np.array([xmin + 0.11 * size, ymax - 0.22 * size])
        _draw_line([centre - 0.5 * arrow, centre + 0.5 * arrow], arrow=True)

        value = ", ".join(f"{v:+.3g}\u2033".replace("-", "\u2212") for v in shift)
        label = ["Model shift (y, x)", f"({value})"]
        _draw_label(
            label if to_scale else label + ["not to scale"], xmin + 0.02 * size, "left"
        )

    if turn:
        # Anticlockwise in the figure.
        drawn = -turn if reflected else turn
        to_scale = abs(drawn) >= 20.0
        direction = "anticlockwise" if drawn > 0.0 else "clockwise"
        angle = drawn if to_scale else np.copysign(30.0, drawn)

        changes = [f"after {flip} flip"] if flip else []
        changes += [scale] if scale else []

        # Below the label, which has a line more for each of `changes`.
        vertex = np.array(
            [xmax - 0.11 * size, ymax - (0.28 + 0.045 * len(changes)) * size]
        )

        def _point(radius, degrees):
            """At an anticlockwise angle from the line which points up."""
            radians = np.deg2rad(degrees)
            return vertex + radius * size * np.array([-np.sin(radians), np.cos(radians)])

        arc = [_point(0.09, value) for value in np.linspace(0.0, angle, 25)]
        _draw_line([vertex, _point(0.13, 0.0)], linestyle=(0, (2, 1.5)))
        _draw_line([vertex, _point(0.13, angle)])
        _draw_line(arc[:-6])
        _draw_line([arc[-7], arc[-1]], arrow=True)

        label = ["Model rotation", f"{abs(turn):.3g}\u00b0 {direction}"]
        label += changes
        _draw_label(
            label if to_scale else label + ["not to scale"], xmax - 0.02 * size, "right"
        )

    elif flip or scale:
        label = ["Model flipped", flip] if flip else ["Model"]
        label += [scale] if scale else []
        _draw_label(label, xmax - 0.02 * size, "right")


def _vector_yx_for_origin(vector_yx, extent, origin_imshow):
    """
    Quiver sibling of :func:`_overlay_yx_for_origin` for ``(y, x, dy, dx)`` rows.

    Under ``"lower"`` the anchor ``y`` is reflected about the extent's y
    midpoint and the ``dy`` component (column 2) is negated, so each arrow
    keeps pointing at the same pixels of the reflected raster. Under
    ``"upper"`` (or with ``vector_yx`` / ``extent`` ``None``) the input is
    returned unchanged. Display-only, like :func:`_overlay_yx_for_origin`.
    """
    if vector_yx is None or extent is None or origin_imshow != "lower":
        return vector_yx

    vector_yx = _overlay_yx_for_origin(vector_yx, extent, origin_imshow)
    vector_yx[..., 2] = -vector_yx[..., 2]
    return vector_yx


def _conf_output_format() -> str:
    """Return the default output_format from config (``"show"``, ``"png"``, etc.).

    An absent config falls back quietly to ``"show"``.  The value itself is not
    validated here — an unsupported format surfaces as matplotlib's own
    ``savefig`` error, which already names the offending format and lists the
    supported ones.
    """
    try:
        from autonerves import conf
        from autonerves.exc import ConfigException
    except ImportError:
        return "show"

    try:
        return conf.instance["visualize"]["general"]["general"]["output_format"]
    except (KeyError, ConfigException):
        return "show"


def _conf_log10_min_value() -> float:
    """Return the log10 colour-scale floor from config (``log10_min_value``)."""
    try:
        from autonerves import conf

        general = conf.instance["visualize"]["general"]["general"]
        return float(general["log10_min_value"])
    except Exception:
        return 1.0e-4


def _conf_ticks(key: str, default: float) -> float:
    try:
        from autonerves import conf

        return float(conf.instance["visualize"]["general"]["ticks"][key])
    except Exception:
        return default


def _conf_ticks_flag(key: str, default: bool) -> bool:
    try:
        from autonerves import conf

        return bool(conf.instance["visualize"]["general"]["ticks"][key])
    except Exception:
        return default


def _inward_ticks(lo: float, hi: float, factor: float, n: int) -> np.ndarray:
    """Return *n* tick positions pulled inward from the extent edges by *factor*."""
    centre = (lo + hi) / 2.0
    return np.linspace(
        centre + (lo - centre) * factor,
        centre + (hi - centre) * factor,
        n,
    )


def _round_ticks(values: np.ndarray, sig: int = 2, max_sig: int = 10) -> np.ndarray:
    """Round *values* to *sig* significant figures, adding figures until distinct ticks stay distinct.

    Two significant figures suit an extent that spans its own magnitude (e.g. -2" to 2"), but on a
    narrow extent far from zero (a few milli-arcseconds at 1.2") every tick rounds to the same value
    and the labels collapse to one repeated number. The significant figures are therefore raised, up
    to *max_sig*, until the rounded ticks are as distinct as the input ticks.

    After rounding, values smaller than 1e-10 of the overall tick scale are
    clamped to zero so that floating-point noise (e.g. 1e-16 centre ticks on
    symmetric extents) does not appear as scientific notation in labels.
    """
    values = np.asarray(values, dtype=float)
    n_distinct = len(np.unique(values))
    for n_sig in range(sig, max(sig, max_sig) + 1):
        with np.errstate(divide="ignore", invalid="ignore"):
            nonzero = np.where(values != 0, np.abs(values), 1.0)
            mags = np.where(
                values != 0, 10 ** (n_sig - 1 - np.floor(np.log10(nonzero))), 1.0
            )
        rounded = np.round(values * mags) / mags
        scale = float(np.max(np.abs(rounded))) if len(rounded) > 0 else 1.0
        if scale > 0:
            rounded[np.abs(rounded) < scale * 1e-10] = 0.0
        if len(np.unique(rounded)) == n_distinct:
            break
    return rounded


def _arcsec_labels(ticks, symbol_over_decimal: Optional[bool] = None) -> List[str]:
    """Format tick values as arcsecond coordinate strings.

    Whole-number tick sets render without a decimal point, so
    ``[-1.0, 0.0, 1.0]`` becomes ``['-1"', '0"', '1"']``.  When whole-number and
    decimal ticks are mixed, the whole-number ticks gain a single decimal place
    (e.g. ``2`` -> ``2.0``) so a lone integer tick reads consistently with its
    neighbours (``2.″0`` rather than ``2″`` beside ``-0.″044``).  By default
    decimal labels keep the suffix form ``3.8"``.  When
    ``ticks.symbol_over_decimal`` is true, labels use the double-prime arcsecond
    symbol and decimal labels place it over the decimal point, e.g. ``3.″8``.

    Parameters
    ----------
    ticks
        The tick values to label.
    symbol_over_decimal
        Per-call override of the ``ticks.symbol_over_decimal`` config flag.
        ``True`` forces the symbol-over-decimal form and ``False`` forces the
        suffix form, whatever the config says.  ``None`` (the default) reads
        the config, so callers that do not pass it behave exactly as before.
    """
    minus_in_math = _conf_ticks_flag("minus_in_math", False)

    def _fmt_minus(label: str) -> str:
        # Replace the ASCII hyphen-minus (U+002D) with the Unicode/math minus
        # (U+2212, matplotlib's own minus glyph) so negative arcsecond labels
        # render with a proper minus sign rather than a hyphen.
        return label.replace("-", "−") if minus_in_math else label

    labels = [f"{v:g}" for v in ticks]
    if any("." in label for label in labels):
        labels = [
            label if "." in label else f"{float(v):.1f}"
            for label, v in zip(labels, ticks)
        ]
    if symbol_over_decimal is None:
        symbol_over_decimal = _conf_ticks_flag("symbol_over_decimal", False)
    if symbol_over_decimal:
        symbol_labels = []
        for label in labels:
            if "." in label:
                int_part, frac_part = label.split(".", 1)
                symbol_labels.append(_fmt_minus(f"{int_part}.″{frac_part}"))
            else:
                symbol_labels.append(_fmt_minus(f"{label}″"))
        return symbol_labels
    return [_fmt_minus(f'{label}"') for label in labels]


def apply_extent(
    ax,
    extent: Tuple[float, float, float, float],
    symbol_over_decimal: Optional[bool] = None,
) -> None:
    """
    Apply axis limits and inward-pulled, rounded, arcsecond-labelled ticks to *ax*.

    Tick count and inward factor are read from ``visualize/general.yaml``
    (``ticks.number_of_ticks_2d`` and ``ticks.extent_factor_2d``), defaulting
    to 3 ticks and factor 0.75.

    ``symbol_over_decimal`` is a per-call override of the
    ``ticks.symbol_over_decimal`` config flag, forwarded to
    :func:`_arcsec_labels`; ``None`` (the default) reads the config.
    """
    factor = _conf_ticks("extent_factor_2d", 0.75)
    n = int(_conf_ticks("number_of_ticks_2d", 3))

    xmin, xmax, ymin, ymax = extent
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    xticks = _round_ticks(_inward_ticks(xmin, xmax, factor, n))
    yticks = _round_ticks(_inward_ticks(ymin, ymax, factor, n))
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels(_arcsec_labels(xticks, symbol_over_decimal=symbol_over_decimal))
    ax.set_yticklabels(_arcsec_labels(yticks, symbol_over_decimal=symbol_over_decimal))

    # The y-tick labels are rotated 90 degrees elsewhere; without an explicit
    # centre alignment a rotated label anchors at its right edge and visually
    # drops below the tick line. Centre them on the tick.
    for label in ax.get_yticklabels():
        label.set_verticalalignment("center")


REGION_COLORS_DEFAULT = ["r", "g", "b", "m", "c", "y"]


def _connected_polygon_groups_from(polygons: List[np.ndarray]) -> List[List[int]]:
    """
    Group polygons into connected pieces, where two polygons are connected if they share a vertex.

    Adjacent cells of a mesh (rectangular cells, Voronoi cells) share their corner vertices exactly,
    so the cells of one source-plane region form a single piece. The separate image-plane regions
    a source region maps to are separate connected components of the data pixels, so they share no
    pixel corner and each stays its own piece.

    Parameters
    ----------
    polygons
        The polygons, each an ``(N, 2)`` array of ``(y, x)`` coordinates.

    Returns
    -------
    The indexes of the polygons in each piece, with pieces ordered by their first polygon.
    """
    total = len(polygons)

    parent = list(range(total))

    def _root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    scale = max(
        (float(np.max(np.abs(polygon))) for polygon in polygons if polygon.size > 0),
        default=0.0,
    )
    tolerance = 1.0e-9 * scale if scale > 0.0 else 1.0e-12

    owner = {}

    for index, polygon in enumerate(polygons):
        for key in map(tuple, np.round(polygon / tolerance).astype(np.int64)):
            other = owner.setdefault(key, index)

            if other != index:
                parent[_root(index)] = _root(other)

    groups = {}

    for index in range(total):
        groups.setdefault(_root(index), []).append(index)

    return sorted(groups.values(), key=lambda group: group[0])


def _label_position_from(polygons: List[np.ndarray]) -> Tuple[float, float]:
    """
    The ``(y, x)`` position of the label of one connected piece of a region.

    A single polygon is labelled at the mean of its vertices. A piece of several polygons is
    labelled at the centre of its polygon nearest the piece's area-weighted centre, so the label
    always lands on the piece even when the piece is not convex.

    Parameters
    ----------
    polygons
        The polygons of the piece, each an ``(N, 2)`` array of ``(y, x)`` coordinates.

    Returns
    -------
    The ``(y, x)`` label position.
    """
    centres = np.asarray([np.mean(polygon, axis=0) for polygon in polygons])

    if len(polygons) == 1:
        return float(centres[0, 0]), float(centres[0, 1])

    areas = np.asarray(
        [
            0.5
            * abs(
                float(
                    np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))
                    - np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1))
                )
            )
            for polygon in polygons
        ]
    )

    weights = areas if np.sum(areas) > 0.0 else np.ones(len(polygons))

    centre = np.sum(centres * weights[:, None], axis=0) / np.sum(weights)

    nearest = int(np.argmin(np.sum((centres - centre) ** 2, axis=1)))

    return float(centres[nearest, 0]), float(centres[nearest, 1])


def plot_regions(
    ax,
    regions,
    region_colors: Optional[List] = None,
    region_alpha: float = 0.25,
    region_labels: Optional[List[str]] = None,
) -> None:
    """
    Draw filled and outlined polygon regions onto *ax*, one colour per region.

    Every region is drawn as one or more closed polygons in the plot's coordinate space (e.g.
    arc-seconds), so the overlay stays aligned with the image however it is zoomed or cropped.

    Parameters
    ----------
    ax
        The matplotlib ``Axes`` to draw onto.
    regions
        A list of regions, where each region is a list of ``(N, 2)`` arrays of ``(y, x)``
        coordinates (a single ``(N, 2)`` array is also accepted for a one-polygon region).
    region_colors
        The colour of each region, cycled if there are more regions than colours. ``None`` uses the
        default cycle ``["r", "g", "b", "m", "c", "y"]``.
    region_alpha
        The alpha of each region's fill; the outline is always drawn opaque.
    region_labels
        A text label for each region, e.g. ``["1", "2"]``, drawn once on every connected piece
        of the region (polygons sharing a vertex are one piece). A region whose polygons are
        the multiple images of one lensed source gets its label once per image, so every image is
        labelled and no label lands on the empty sky between them; a source-plane region made of
        many touching mesh cells gets a single label rather than one per cell. ``None`` draws no
        labels.
    """
    if regions is None:
        return

    colors = region_colors if region_colors is not None else REGION_COLORS_DEFAULT

    for i, region in enumerate(regions):
        if region is None:
            continue

        if isinstance(region, np.ndarray) and region.ndim == 2:
            polygons = [region]
        else:
            polygons = list(region)

        color = colors[i % len(colors)]

        points = []

        for polygon in polygons:
            polygon = np.asarray(polygon, dtype=float).reshape(-1, 2)

            if polygon.shape[0] < 3:
                continue

            points.append(polygon)

            ax.fill(
                polygon[:, 1], polygon[:, 0], color=color, alpha=region_alpha, zorder=4
            )
            ax.plot(polygon[:, 1], polygon[:, 0], color=color, linewidth=1, zorder=5)

        if region_labels is not None and i < len(region_labels) and len(points) > 0:
            # One label per connected piece of the region -- not one at the centre of all its
            # polygons, and not one per polygon. A region whose polygons are the multiple images
            # of a lensed source has its polygons on opposite sides of the lens, so a single
            # label at their combined mean lands between them, on empty sky. A source-plane
            # region is the union of its mesh cells, so a label per polygon stamps it once per
            # cell. Polygons sharing a vertex are one piece: touching mesh cells merge, separate
            # images do not.
            for group in _connected_polygon_groups_from(points):
                y_label, x_label = _label_position_from([points[j] for j in group])

                ax.annotate(
                    str(region_labels[i]),
                    xy=(x_label, y_label),
                    color=color,
                    fontsize=12,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=6,
                )
