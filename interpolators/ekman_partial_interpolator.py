"""Bottom EkmanSlip on eligible horizontal faces; native partial slip elsewhere.

This interpolator represents the rotation and decay of ocean currents near the
seabed using a bottom Ekman spiral. It applies this "EkmanSlip" correction only
in eligible bottom cells and applies standard PartialSlip elsewhere, as
described in the Cell Selection section.

Usage
-----
With this repository on Python's import path and an existing Parcels FieldSet:

    from interpolators.ekman_partial_interpolator import XEkmanPartialslip

    fieldset.UVW.interp_method = XEkmanPartialslip(
        fieldset.UVW, k_m=0.005, f=1e-4, min_bottom_depth=300.0,
    )

The default k_m=0.005 m^2/s is a constant effective vertical eddy viscosity.
The default f=1e-4 s^-1 is a conventional Northern Hemisphere reference value.

Together these defaults give delta_e=10 m. With delta_e=10 m, the Ekman spiral
mainly affects the first 30 m above the bottom boundary face. Above this value,
the velocity approaches asymptotically the reference current interpolated
horizontally on the cell’s upper face.

The sign of f selects the hemisphere; for Southern Hemisphere simulations, use
a negative f (e.g. f=-1e-4): changing only its sign preserves delta_e value and
automatically reverses the spiral rotation.

Only the U and V components are modified by EkmanSlip; Ekman spiral's effects on
W are not considered by this interpolator.

Cell selection
--------------
EkmanSlip is selected in a cell when these conditions are simultaneously verified:

- All four upper nodes are wet and all four lower nodes are non-wet (U=V=W=0)
  (This identifies a cell with a lower dry face and no dry vertical side-wall
  within the cell).

- The LOWER FACE is strictly deeper than min_bottom_depth.
  (The default min_bottom_depth is set to 300 m to reduce overlap with bottom Ekman
  dynamics already represented by the input model. This value is based on a short
  original study-area analysis of the Copernicus dataset).

Standard PartialSlip (a = b = 0.5) is applied to cells - that are not already treated
by the EkmanSlip correction - with one or more dry faces (vertical walls, shallow
bottom faces, including mixed bottom/side-wall configurations).

Velocity profile
----------------
Within an eligible cell, h = lower_face_depth - particle_depth. The reference
u_g, v_g is interpolated horizontally and in time on the UPPER FACE of that
cell.
The bottom-Ekman profile replaces horizontal interpolation in either hemisphere:

    delta_e = sqrt(2 * k_m / abs(f))
    s = sign(f)
    u = u_g - exp(-h/delta_e) * (u_g*cos(h/delta_e) + s*v_g*sin(h/delta_e))
    v = v_g + exp(-h/delta_e) * (s*u_g*sin(h/delta_e) - v_g*cos(h/delta_e))

Here s=+1 in the Northern Hemisphere and s=-1 in the Southern Hemisphere.

Here delta_e is the e-folding length in metres, not a cutoff height. The profile
extends through the full cell (there is no cutoff at 3*delta_e). Its bottom limit
is u = v = 0, and it approaches the reference current as h/delta_e increases.
For cell height H the upper-face residual has magnitude
hypot(u_g, v_g)*exp(-H/delta_e); exact matching to the cell above is not imposed.

Requirements
------------
Tested with Parcels 4.0.3.dev64, commit f9319788f4d2, NumPy and Dask.

Use a rectilinear, collocated A-grid with fixed depth levels increasing
DOWNWARDS in metres. U, V and optional W must share the same grid and data
dimensions.
"""

import numpy as np
from dask import compute, is_dask_collection
from parcels.interpolators._base import VectorInterpolator
from parcels.interpolators._xinterpolators import _get_corner_data_Agrid


def _linear_from_corners(corners, xsi, eta, zeta, tau):
    """Native XLinear arithmetic, reusing already gathered corner values."""
    if corners.shape[0] == 2:
        corners = corners[0] * (1 - tau[np.newaxis, :]) + corners[1] * tau[np.newaxis, :]
    else:
        corners = corners[0]
    if corners.shape[0] == 2:
        corners = corners[0] * (1 - zeta[np.newaxis, :]) + corners[1] * zeta[np.newaxis, :]
    else:
        corners = corners[0]
    return ((1 - xsi) * (1 - eta) * corners[0, 0]
            + xsi * (1 - eta) * corners[0, 1]
            + (1 - xsi) * eta * corners[1, 0]
            + xsi * eta * corners[1, 1])


def ekman_velocity(u_g, v_g, height, delta_e, s):
    """Full-cell spiral; s=sign(f), velocities in m/s, height in metres."""
    u = u_g - np.exp(-height / delta_e) * (
        u_g * np.cos(height / delta_e) + s * v_g * np.sin(height / delta_e)
    )
    v = v_g + np.exp(-height / delta_e) * (
        s * u_g * np.sin(height / delta_e) - v_g * np.cos(height / delta_e)
    )
    return u, v


class XEkmanPartialslip(VectorInterpolator):
    """Choose the boundary scheme from the current cell's eight nodes.

    Parameters
    ----------
    vectorfield : parcels.VectorField
        Velocity field to attach to
    k_m : float, default 0.005
        Positive, finite vertical eddy viscosity in m^2/s.
    f : float, default 1e-4
        Finite, nonzero Coriolis parameter in s^-1.
        The positive default is a conventional Northern Hemisphere reference.
        Use a negative value for the Southern Hemisphere (e.g. -1e-4).
        Its sign automatically sets the spiral rotation through s=sign(f);
    min_bottom_depth : float, default 300.0
        Minimum lower-face depth in metres, positive down.
    """

    def __init__(self, vectorfield, *, k_m=0.005, f=1e-4, min_bottom_depth=300.0):
        grid = vectorfield.grid
        if any(np.ndim(a) != 1 for a in (grid.depth, grid.lat, grid.lon)):
            raise ValueError("A rectilinear grid with fixed depth levels is required")
        if len(grid.depth) < 2 or np.any(np.diff(grid.depth) <= 0):
            raise ValueError("Depth must increase downwards and contain at least two nodes")
        for field in (vectorfield.V, vectorfield.W):
            if field is not None and (field.grid is not grid or field.data.dims != vectorfield.U.data.dims):
                raise ValueError("U, V and W must be collocated on the same A-grid")
        if not np.isfinite(k_m) or k_m <= 0:
            raise ValueError("k_m must be positive and finite")
        if not np.isfinite(f) or f == 0:
            raise ValueError("f must be nonzero and finite")
        delta_e = np.sqrt(2 * float(k_m) / abs(float(f)))
        if not np.isfinite(delta_e) or delta_e <= 0:
            raise ValueError("delta_e must be positive and finite")
        self.delta_e = float(delta_e)
        self.sign_f = float(np.sign(f))
        self.min_bottom_depth = float(min_bottom_depth)

    def interp(self, particle_positions, grid_positions, vectorfield):
        grid = vectorfield.grid
        xi, xsi = grid_positions["X"]["index"], grid_positions["X"]["bcoord"]
        yi, eta = grid_positions["Y"]["index"], grid_positions["Y"]["bcoord"]
        zi, zeta = grid_positions["Z"]["index"], grid_positions["Z"]["bcoord"]
        ti, tau = grid_positions["T"]["index"], grid_positions["T"]["bcoord"]
        lenT = 2 if np.any(tau > 0) else 1
        lenZ = 2
        npart = len(xsi)

        corners = []
        for field in (vectorfield.U, vectorfield.V, vectorfield.W):
            if field is not None:
                axis_dim = grid.get_axis_dim_mapping(field.data.dims)
                corners.append(_get_corner_data_Agrid(
                    field.data, ti, zi, yi, xi, lenT, lenZ, npart, axis_dim
                ))
        if any(is_dask_collection(values) for values in corners):
            corners = compute(*corners)
        corner_u, corner_v = corners[:2]
        corner_w = corners[2] if vectorfield.W is not None else None

        # Same predicate and first time record as native _Spatialslip.
        node_is_land = np.isclose(corner_u[0], 0.0) & np.isclose(corner_v[0], 0.0)
        if corner_w is not None:
            node_is_land &= np.isclose(corner_w[0], 0.0)
        # At an exact upper level, use that level alone for boundary selection.
        at_level = zeta == 0
        node_is_land[1, :, :, at_level] = node_is_land[0, :, :, at_level]

        def is_land(zi, yi, xi):
            return node_is_land[zi, yi, xi]

        bottom_land = (is_land(1, 0, 0) & is_land(1, 0, 1)
                       & is_land(1, 1, 0) & is_land(1, 1, 1))
        upper_wet = (~is_land(0, 0, 0) & ~is_land(0, 0, 1)
                     & ~is_land(0, 1, 0) & ~is_land(0, 1, 1))
        bottom_depth = grid.depth[np.clip(zi + 1, 0, len(grid.depth) - 1)]
        ekman = (bottom_land & upper_wet & (bottom_depth > self.min_bottom_depth)
                 & (zeta > 0) & (zeta < 1) & (zi >= 0) & (yi >= 0) & (xi >= 0))

        u = _linear_from_corners(corner_u, xsi, eta, zeta, tau)
        v = _linear_from_corners(corner_v, xsi, eta, zeta, tau)
        w = (_linear_from_corners(corner_w, xsi, eta, zeta, tau)
             if corner_w is not None else np.zeros_like(u))

        # Native partial-slip factors. Eligible Ekman cells have no land side
        # faces; only the lower-face partial factor must be explicitly excluded.
        if np.any(~ekman):
            a, b = 0.5, 0.5
            f_u = np.ones_like(xsi)
            land = is_land(0, 0, 0) & is_land(0, 0, 1) & is_land(1, 0, 0) & is_land(1, 0, 1) & (eta > 0)
            f_u[land] = f_u[land] * (a + b * eta[land]) / eta[land]

            land = is_land(0, 1, 0) & is_land(0, 1, 1) & is_land(1, 1, 0) & is_land(1, 1, 1) & (eta < 1)
            f_u[land] = f_u[land] * (1 - b * eta[land]) / (1 - eta[land])

            land = is_land(1, 0, 0) & is_land(1, 0, 1) & is_land(1, 1, 0) & is_land(1, 1, 1) & (zeta < 1) & ~ekman
            f_u[land] = f_u[land] * (1 - b * zeta[land]) / (1 - zeta[land])

            u = u * f_u

            f_v = np.ones_like(eta)
            land = is_land(0, 0, 0) & is_land(0, 1, 0) & is_land(1, 0, 0) & is_land(1, 1, 0) & (xsi > 0)
            f_v[land] = f_v[land] * (a + b * xsi[land]) / xsi[land]

            land = is_land(0, 0, 1) & is_land(0, 1, 1) & is_land(1, 0, 1) & is_land(1, 1, 1) & (xsi < 1)
            f_v[land] = f_v[land] * (1 - b * xsi[land]) / (1 - xsi[land])

            land = is_land(1, 0, 0) & is_land(1, 0, 1) & is_land(1, 1, 0) & is_land(1, 1, 1) & (zeta < 1) & ~ekman
            f_v[land] = f_v[land] * (1 - b * zeta[land]) / (1 - zeta[land])

            v = v * f_v

            if vectorfield.W:
                f_w = np.ones_like(zeta)
                last_z = 1
                land = (
                    is_land(0, 0, 0) & is_land(0, 0, 1) & is_land(last_z, 0, 0) & is_land(last_z, 0, 1) & (eta > 0)
                )
                f_w[land] = f_w[land] * (a + b * eta[land]) / eta[land]

                land = (
                    is_land(0, 1, 0) & is_land(0, 1, 1) & is_land(last_z, 1, 0) & is_land(last_z, 1, 1) & (eta < 1)
                )
                f_w[land] = f_w[land] * (1 - b * eta[land]) / (1 - eta[land])

                land = (
                    is_land(0, 0, 0) & is_land(0, 1, 0) & is_land(last_z, 0, 0) & is_land(last_z, 1, 0) & (xsi > 0)
                )
                f_w[land] = f_w[land] * (a + b * xsi[land]) / xsi[land]

                land = (
                    is_land(0, 0, 1) & is_land(0, 1, 1) & is_land(last_z, 0, 1) & is_land(last_z, 1, 1) & (xsi < 1)
                )
                f_w[land] = f_w[land] * (1 - b * xsi[land]) / (1 - xsi[land])
                w = w * f_w
            else:
                w = np.zeros_like(u)


        if np.any(ekman):
            # Upper-face reference from the same corners: no extra field sample.
            u_g = _linear_from_corners(corner_u[:, :1, :, :, ekman],
                                      xsi[ekman], eta[ekman], zeta[ekman], tau[ekman])
            v_g = _linear_from_corners(corner_v[:, :1, :, :, ekman],
                                      xsi[ekman], eta[ekman], zeta[ekman], tau[ekman])
            height = bottom_depth[ekman] - np.broadcast_to(particle_positions["z"], u.shape)[ekman]
            u[ekman], v[ekman] = ekman_velocity(u_g, v_g, height, self.delta_e, self.sign_f)

        # Rotate physical velocities before converting to angular coordinates.
        if grid.mesh.is_spherical():
            deg2m = grid.deg2m
            u /= deg2m * np.cos(np.deg2rad(particle_positions["y"]))
            v /= deg2m
        return u, v, w
