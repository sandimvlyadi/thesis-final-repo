"""Draw every thesis figure of a run folder into ``<run>/figures`` and write ``keterangan.md`` (draft captions).

Fail-soft: a figure that cannot be drawn is skipped with a reason, and an error in one figure never stops the
others or the pipeline.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig


def make_figures(run_dir: Path, fig_cfg: DictConfig, log=print) -> dict[str, str]:
    """Returns ``{figure name: 'ok' | 'skip: <reason>' | 'error: <message>'}``."""
    from .data import load_run
    from .plots import FIGURES, Skip
    from .style import Style

    out_dir = run_dir / 'figures'
    out_dir.mkdir(exist_ok=True)
    rd = load_run(run_dir)
    st = Style(fig_cfg.font, fig_cfg.width_cm, fig_cfg.decimal_comma)
    formats = list(fig_cfg.formats)
    status: dict[str, str] = {}
    sections: list[str] = []
    for build in FIGURES:
        name = build.__name__
        try:
            f = build(rd, st)
        except Skip as exc:
            status[name] = f'skip: {exc}'
            continue
        except Exception as exc:  # noqa: BLE001 - a broken figure must never fail the run
            status[name] = f'error: {type(exc).__name__}: {exc}'
            continue
        paths = st.save(f.fig, out_dir, f.name, formats, fig_cfg.dpi)
        status[name] = 'ok'
        files = ', '.join(f'`{p.name}`' for p in paths)
        notes = ''.join(f'- {n}\n' for n in f.notes)
        sections.append(f'## {f.name}\n\nBerkas: {files}\n\n**Draf keterangan.** {f.caption}\n\n{notes}')

    skipped = [f'- `{k}`: {v}' for k, v in status.items() if v != 'ok']
    font_note = '' if st.font == fig_cfg.font else f' (font {fig_cfg.font} tidak terpasang; dipakai pengganti)'
    header = (
        f'# Gambar untuk tesis: {run_dir.name}\n\n'
        f'Dibuat dari `results.json` ({rd.results.get("created", "?")}), seed: {", ".join(rd.seeds)}. '
        f'Font: {st.font}{font_note}; lebar {fig_cfg.width_cm:g} cm (ukuran cetak akhir, jangan diskalakan).\n'
    )
    if skipped:
        header += '\nTidak dibuat:\n' + '\n'.join(skipped) + '\n'
    (out_dir / 'keterangan.md').write_text(header + '\n' + '\n'.join(sections))
    ok = sum(v == 'ok' for v in status.values())
    log(f'Figures: {ok}/{len(status)} in {out_dir}')
    for k, v in status.items():
        if v.startswith('error'):
            log(f'Warning: figure {k} failed: {v[7:]}')
    return status
