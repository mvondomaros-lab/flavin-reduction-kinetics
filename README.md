# Flavin reduction kinetics

Kinetic analysis of FAD and FMN reduction over Ni under H₂ at pH 8 and pH 10.

The notebook fits a zero-order rate law to the reduced flavin fractions and
compares it with first-order, saturable, two-step and time-offset models.

## Contents

| Path | Description |
| --- | --- |
| `kinetic_analysis.ipynb` | Analysis notebook |
| `flavin_kinetics.py` | Rate laws, fits and statistics used by the notebook |
| `data/reduced_fractions.json` | Reduced flavin fractions of all replicates, with the experimental conditions |

The data were measured by Oskari J. Lehtinen, Delfina P. Henriques Pereira and
Medhin T. Yasin under the supervision of Martina Preiner (Max Planck Institute for
Terrestrial Microbiology, Marburg).
The analysis builds on an initial kinetic model by Assma Choudna (Philipps-University
Marburg).

Running the notebook writes all reported values and the time-course figure to `output/`.

## Reproducing the analysis

Install [Pixi](https://pixi.sh) and run:

```console
pixi run analysis
```

The locked environment and the fixed bootstrap seed reproduce the reported values.

## License

The code is available under the [MIT License](LICENSE). The data in `data/` are
available under the [Creative Commons Attribution 4.0 International License](data/LICENSE).
