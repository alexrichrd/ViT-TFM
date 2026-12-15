# Data

Everything except ```cells/MLData001.mat``` has to be generated or downloaded. The directory should have the following structure:
```
data/
├── training/     allDisplacements.h5, allTractions.h5    (synthetic)
├── validation/   allDisplacements.h5, allTractions.h5    (synthetic)
├── test/         allDisplacements.h5, allTractions.h5    (synthetic)
├── cells/        MLData001.mat                           (experimental)
└── bfttc/        *_input.mat, *_output.mat               (exchange with MATLAB)
```

## Synthetic data

Pairs of dimensionless displacement and traction fields are generated based on the algorithm implemented in <https://gitlab.tu-dortmund.de/cmt/kierfeld/mltfm>. Each sample consists of 10 to 50
circular traction patches and the analytical solution for the resulting substrate displacement on a 104 x 104 grid.
Example use:

```bash
uv run python -m vit_tfm.data_generation --use test --samples 100 --processes 10
uv run python -m vit_tfm.data_generation --use validation --samples 3000 --processes 20
uv run python -m vit_tfm.data_generation --use training --samples 25000 --processes 20
```

The resulting files contain one block per process:

| File | Key | Shape |
| --- | --- | --- |
| `allDisplacements.h5` | `dspl` | `(processes, samples per process, 104, 104, 2)` |
| `allTractions.h5` | `trac` | `(processes, samples per process, 104, 104, 3)` |

The third channel of the traction fields holds the index of the traction patch a grid point belongs to, with 0 indicating background.


## Experimental data

`cells/MLData001.mat` is the substrate displacement caused by an NIH 3T3 cell. It is one of 14 samples published
with

> Y.-L. Wang and Y.-C. Lin. Traction force microscopy by deep learning. Biophysical Journal 120(15), 3079-3090, 2021.

The complete data set is available at <https://cmu.app.box.com/s/n34hbfopwa3r6rftvtfn4ckc403hk43d>.

| Key | Content |
| --- | --- |
| `dspl` | displacement field, shape `(104, 104, 2)` |
| `brdx`, `brdy` | coords of the cell border |

## BFTTC

The notebooks write the displacement fields for Bayesian Fourier transform traction cytometry to `bfttc/*_input.mat`.
The Matlab script `baselines/bfttc/run_bfttc.m` turns them into `bfttc/*_output.mat`.
