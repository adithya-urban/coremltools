"""Run a matched #2945 model pair through the native Core ML CPU runtime on macOS."""
from pathlib import Path
import platform
import sys
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("when", choices=["reproduce","verify"],
                    help="reproduce asserts the known repair-off/repair-on split; verify requires both models to pass")
parser.add_argument("--size", type=int, default=100)
args = parser.parse_args()
if sys.platform != "darwin":
    raise SystemExit("Run this check on macOS: Core ML prediction is unavailable on Linux.")
import coremltools as ct
import numpy as np

root = Path(__file__).resolve().parent
data = np.load(root/f"case_{args.size}.npz")
ref = data["reference"]
print(platform.platform(), "coremltools", ct.__version__, "ComputeUnit.CPU_ONLY")
observed = {}
for label in ["without_pass", "with_pass"]:
    model=ct.models.MLModel(str(root/f"{label}_{args.size}.mlpackage"),
                            compute_units=ct.ComputeUnit.CPU_ONLY)
    inputs={i.name:data[i.name] for i in model.get_spec().description.input}
    result=np.asarray(next(iter(model.predict(inputs).values()))).reshape(ref.shape)
    observed[label] = result
    print(label, "nonfinite =", int(np.count_nonzero(~np.isfinite(result))),
          "max_abs_error =", float(np.max(np.abs(result-ref))))
np.testing.assert_allclose(observed["without_pass"],ref,atol=4e-6,rtol=4e-6)
if args.when=="reproduce":
    if not np.isnan(observed["with_pass"]).any():
        raise AssertionError("The pass-enabled package did not reproduce the reported NaN.")
else:
    np.testing.assert_allclose(observed["with_pass"],ref,atol=4e-6,rtol=4e-6)
