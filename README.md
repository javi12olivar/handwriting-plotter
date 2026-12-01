# Handwriting Plotter

Turn handwriting into reusable pen paths and write new text with a browser-based editor. Export SVG paths for a pen plotter or a 3D printer fitted with a pen holder. This is an early work-in-progress project.

## Try the editor

Download `editor.html` and open it in a browser. It works offline and contains an example handwriting bank. Type text, select a letter variant and paper size, and download an SVG. For a plotter converter that accepts only straight segments, enable **SVG with lines only**. The editor supports optional page-count fitting and grid alignment.

The example bank is one person's handwriting, with manually refined and inferred letter variants. It is included to demonstrate the format and the editor. Output quality depends on the bank, pen and machine calibration.

## Create your own handwriting bank

The Python prototype converts photographed handwriting into centerline paths and adds labeled samples to a JSON bank. Its command names retain the original Spanish identifiers. The image processing uses OpenCV, NumPy and SciPy.

```bash
python -m pip install -r requirements.txt
python src/handwriting.py --help
python src/handwriting.py cobertura --banco examples/sample-bank.json
```

Work on your own copy of the bank. Samples can be letters, letter pairs or complete words. Measure the crop in pixels from the top left of the photo, the baseline inside that crop, and the number of pixels per grid square. For example, with a photograph named `sample.jpg`:

```bash
python src/handwriting.py agregar sample.jpg a --zona 120 200 25 31 --base-y 22 --px-cuadro 30 --variante A --banco my-bank.json
```

This command requires an existing bank. Start by copying `examples/sample-bank.json` to `my-bank.json`, remove the sample entries you intend to replace, and preserve the `version`, spacing parameters and `muestras` object. An inferred A, B or C sample is replaced by a newly added sample. A confirmed sample cannot be silently overwritten. The prototype requires manual crop selection and review. A photograph captures the final ink, so the pen's original stroke order is estimated.

To vectorize an existing image region and inspect the mask:

```bash
python src/handwriting.py copiar sample.jpg --zona 120 200 100 40 --px-cuadro 30 --suavizado pulido --svg trace.svg --mascara mask.png
```

The image processing separates ink from the paper grid, thins the mask, traverses the resulting pixel graph and smooths paths. The current thresholds are tuned to the sample photos and may need adjustment with `--contraste`. Lighting, perspective, grid color and low resolution can change the result. Inspect the mask and paths, particularly crossings, dots and accents.

## Using a custom bank in the editor

The included editor is a standalone HTML file with the example bank embedded. The Python bank creation prototype does not yet include a supported custom-bank import into the editor. Adding that bridge is a planned improvement. The Python command `escribir` can compose text from a custom bank and export SVG in the meantime:

```bash
python src/handwriting.py escribir --banco my-bank.json --texto "Hello world." --svg result.svg
```

Use `--perfil A`, `B` or `C` to pick a variant, `--suavizado pulido` for curves, and `--solo-lineas` for a line-only SVG. The prototype supports A4 and custom page dimensions, as described in `escribir --help`.

## Plotting

SVG export contains pen paths and dimensions in millimeters. The grid in the editor is a preview and is omitted from the export. Convert each SVG page to G-code with software configured for your printer's firmware, origin, motion limits and pen-up/pen-down mechanism. Check the preview and calibrate the pen and paper before writing. The repository does not include a machine-specific G-code profile.

## Privacy

This repository contains derived handwriting paths and examples. Source photographs and original page images are excluded, and the example bank has had source filenames and crop metadata removed. The standalone editor runs locally. New banks may record source filenames and crop coordinates; review and remove that metadata before sharing. Only use samples you have permission to process and share.

## Current limitations

- Recognition, crop selection, labeling and cleanup are not automatic.
- The example bank does not reproduce every possible symbol, layout or writing style.
- Fitting text to a requested page count is best-effort and reports when it cannot reach the requested count.
- The 3D-printer workflow has not been verified against a particular machine.
- Python command names retain their original Spanish identifiers.

## References

- [InkSight](https://github.com/google-research/inksight) explores recovery of digital ink from handwriting images.
- [Hershey Text guide](https://cdn.evilmadscientist.com/dl/ad/public/HersheyText_v30r5.pdf) describes stroke fonts for pen plotters.

To rebuild the standalone editor after modifying its interface, run `python build.py`. The checked-in `src/ink-data.json` contains the compiled example paths.

## License

MIT. See [LICENSE](LICENSE).

