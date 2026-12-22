# Parcels Contributions Repository
Repository where users can contribute Kernels, Interpolators, and code snippets for [Parcels](https://github.com/OceanParcels/parcels).

## What can you do in this repository?
* Browse available [Kernels](#kernels), [Interpolators](#interpolators), and [Code Snippets](#code-snippets) from experienced Parcels users (and group members)
* Provide a Kernel, Interpolator, or Code Snippet (via PR) - either if you have a generally-applicable short code people frequently reuse, or you you want to provide a snippet to a still-open question
* Browse frequent questions, if you have a specific question, to see if an answer exists: https://github.com/OceanParcels/parcels_contributions/wiki/Frequently-Asked-Questions-(FAQ)
* Provide a question (if not already existent) via the Parcels main issue tracker: https://github.com/OceanParcels/parcels/issues

> [!NOTE]
> Because of the [major API change](https://docs.parcels-code.org/en/latest/user_guide/v4-migration.html) from Parcels v3 to v4, v3-compatible Kernels and Code Snippets will not work with v4, and vice versa.

## Kernels

### v4-compatible

### v3-compatible
- [Stochastic beaching](Kernels/v3/stochastic_beaching.py) by [@VictorOnink](https://github.com/VictorOnink)
- [Stokes drift depth](Kernels/v3/stokes_drift_depth.py) by [@VictorOnink](https://github.com/VictorOnink)
- [Tides Kernels](Kernels/v3/tides_kernels.py) by [@MeikeBos](https://github.com/MeikeBos)
- [Windmixing KPP](Kernels/v3/windmixing_KPP.py) by [@VictorOnink](https://github.com/VictorOnink)

## Interpolators
_Since Interpolators were only introduced in Parcels v4, there are no v3-compatible Interpolators._
- [Bottom Ekman spiral interpolator](Interpolators/v4/ekman_partial_interpolator.py) by [@paolobellinopasquali](https://github.com/paolobellinopasquali)


## Code Snippets

### v4-compatible

### v3-compatible
- [Distance to land](Snippets/v3/distance_to_land.py) by [@VictorOnink](https://github.com/VictorOnink)
- [Particle release tutorial](Snippets/v3/parcels_tutorial-LGN_ParticleRelease.ipynb) by [@Gomez023](https://github.com/Gomez023)
- [Regular grid interpolation](Snippets/v3/regular_grid_interpolation.py) by [@CKehl](https://github.com/CKehl)
- [Regular grid sampling](Snippets/v3/regular_grid_sample.py) by [@CKehl](https://github.com/CKehl)
- [Transform to VTK](Snippets/v3/transform_to_vtk.py) by [@CKehl](https://github.com/CKehl)


## How to contribute your custom Kernel, Interpolator, or Code Snippet?
Please do so via a [pull request](https://github.com/OceanParcels/parcels_contributions/pulls). You can either
1. Add a new Kernel, Interpolator, or Code Snippet by creating a new file in the appropriate folder of this repository, and then add a link to that file here to the README.
2. Add a link to an external resource (e.g., a GitHub gist or repository) in the relevant section in the README.

In either case, make sure to provide a clear description and usage instructions at the top of the file(s).
