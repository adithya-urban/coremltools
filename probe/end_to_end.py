"""Synthetic end-to-end Core ML probe for apple/coremltools#2945.

Regenerates StableHLO, runs both Core ML pipelines, then checks native
CPU output against JAX. No model downloads or credentials are needed.
"""
import argparse
from pathlib import Path
import platform
import sys

import coremltools as ct
import jax
from jax import lax
from jax._src.interpreters import mlir
from jax._src.lib.mlir import ir
import jax.numpy as jnp
import numpy as np
from stablehlo_coreml import build_pass_pipeline, convert

NAMES = ("diagonal", "mask", "rhs", "inverse", "index", "slot", "noise")
PASS = "common::loop_invariant_elimination"
SIZES = (100, 400, 1554)


def solve(diagonal, mask, rhs, inverse, index, slot, noise):
    median = jnp.median(jnp.abs(noise))

    def multiply(x, y):
        x, y = x * mask, y * mask
        return ((diagonal[0] * x + diagonal[1] * y) * mask,
                (diagonal[2] * x + diagonal[3] * y) * mask)

    def precondition(x, y):
        pair = jnp.stack([x[index], y[index]], axis=1)
        scattered = jnp.concatenate((inverse @ pair, jnp.zeros((1, 2), dtype=pair.dtype)))[slot]
        return scattered[:, 0], scattered[:, 1]

    def advance(state):
        point, counter = state
        r0, r1 = -rhs[0] * mask, -rhs[1] * mask
        d0, d1 = precondition(r0, r1)
        inner = jnp.sum(r0 * d0 + r1 * d1)
        zero = jnp.zeros_like(r0)

        def step(i, carry):
            x0, x1, r0, r1, d0, d1, product, active = carry
            a0, a1 = multiply(d0, d1)
            curvature = jnp.sum(d0 * a0 + d1 * a1)
            bound = 1e-12 * jnp.sum(d0 ** 2 + d1 ** 2) * median
            negative = jnp.zeros((), bool) & (curvature <= bound)
            first = active & negative & (i == 0)
            x0, x1 = jnp.where(first, d0, x0), jnp.where(first, d1, x1)
            active = active & ~negative
            alpha = jnp.where(active, product / jnp.where(active, curvature, 1.0), 0.0)
            x0, x1 = x0 + alpha * d0, x1 + alpha * d1
            r0, r1 = r0 - alpha * a0, r1 - alpha * a1
            p0, p1 = precondition(r0, r1)
            updated = jnp.sum(r0 * p0 + r1 * p1)
            beta = updated / jnp.maximum(product, 1e-30)
            return (x0, x1, r0, r1, jnp.where(active, p0 + beta * d0, d0),
                    jnp.where(active, p1 + beta * d1, d1), jnp.where(active, updated, product), active)

        solved = lax.fori_loop(0, 10, step, (zero, zero, r0, r1, d0, d1, inner, jnp.asarray(True)))
        return point + jnp.stack(solved[:2]), counter + 1

    result, _ = lax.while_loop(lambda state: state[1] < 1, advance,
                               (jnp.zeros_like(rhs), jnp.zeros((), jnp.int32)))
    return result


def fixture(size):
    rng = np.random.default_rng(0)
    ring = np.arange(size)
    offsets = (-3, -2, -1, 1, 2, 3)
    coupling = -np.abs(rng.normal(size=(3, size))) * 0.3
    weights = np.stack([
        coupling[abs(delta) - 1, ring if delta > 0 else (ring + delta) % size]
        for delta in offsets
    ])
    main = -weights.sum(axis=0) + 0.05
    coefficients = np.stack((main, 0.1 * main, 0.1 * main, main))
    mask = np.ones(size)
    mask[::4] = 0
    active = np.flatnonzero(mask)
    slots = np.full(size, len(active))
    slots[active] = np.arange(len(active))
    matrix = np.diag(main)
    for weight, delta in zip(weights, offsets, strict=True):
        matrix[ring, (ring + delta) % size] += weight
    preconditioner = np.linalg.inv(matrix[np.ix_(active, active)] + 0.1 * np.eye(len(active)))
    return tuple(np.asarray(x, dtype=dtype) for x, dtype in zip(
        (coefficients, mask, rng.normal(size=(2, size)), preconditioner,
         active, slots, rng.normal(size=2 * size)),
        ("float32", "float32", "float32", "float32", "int32", "int32", "float32"),
        strict=True,
    ))


def build(hlo, *, optimize, export_only):
    pipeline = build_pass_pipeline()
    if not optimize:
        pipeline.remove_passes([PASS])
    target = ct.target.iOS18
    module = ir.Module.parse(hlo, context=mlir.make_ir_context())
    program = convert(module, minimum_deployment_target=target)
    return ct.convert(
        program, source="milinternal", minimum_deployment_target=target,
        pass_pipeline=pipeline, compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_ONLY, skip_model_load=export_only,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--check-fixture", type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin" and not args.export_only:
        parser.error("--export-only is required outside macOS")
    jitted = jax.jit(solve)
    print(platform.platform(), f"{jax.__version__=} {ct.__version__=} {np.__version__=}", flush=True)
    for size in args.sizes:
        arrays = fixture(size)
        expected = np.asarray(jitted(*arrays))
        if args.check_fixture:
            with np.load(args.check_fixture / f"case_{size}.npz") as saved:
                for name, data in zip(NAMES, arrays, strict=True):
                    np.testing.assert_array_equal(data, saved[name])
                np.testing.assert_allclose(expected, saved["reference"], rtol=4e-6, atol=4e-6)
        types = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in arrays)
        hlo = jax.export.export(jitted)(*types).mlir_module()
        inputs = dict(zip(NAMES, arrays, strict=True))
        observed = {}
        for enabled in (False, True):
            model = build(hlo, optimize=enabled, export_only=args.export_only)
            print(f"Size {size}, pass={enabled}: exported ML Program", flush=True)
            if not args.export_only:
                feeds = {x.name: inputs[x.name] for x in model.get_spec().description.input}
                (output,) = model.predict(feeds).values()
                prediction = np.asarray(output).reshape(expected.shape)
                observed[enabled] = prediction
                nonfinite = np.count_nonzero(~np.isfinite(prediction))
                maximum = np.max(np.abs(prediction - expected))
                print(f"Size {size}, pass={enabled}: nonfinite={nonfinite}, max_abs_error={maximum}", flush=True)
        if args.export_only:
            continue
        np.testing.assert_allclose(observed[False], expected, atol=4e-6, rtol=4e-6)
        if np.isnan(observed[True]).any():
            print(f"RESULT size={size}: NaNs only with loop-invariant elimination enabled", flush=True)
        else:
            np.testing.assert_allclose(observed[True], expected, atol=4e-6, rtol=4e-6)
            print(f"RESULT size={size}: both pipelines agree with JAX", flush=True)


if __name__ == "__main__":
    main()
