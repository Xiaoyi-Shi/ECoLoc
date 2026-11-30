"""Estimate a moving-to-fixed scanner RAS transform with SimpleITK."""

import argparse

import numpy as np
import SimpleITK as sitk


def moving_to_fixed_ras(transform):
    # ITK maps a fixed point to its moving-image sampling point in LPS.
    origin = np.asarray(transform.TransformPoint((0., 0., 0.)))
    matrix = np.eye(4)
    matrix[:3, 3] = origin
    for axis, point in enumerate(np.eye(3)):
        matrix[:3, axis] = np.asarray(transform.TransformPoint(tuple(point))) - origin
    lps_to_ras = np.diag([-1., -1., 1., 1.])
    return lps_to_ras @ np.linalg.inv(matrix) @ lps_to_ras


def registration(fixed, moving, transform):
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(50)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(0.25, 42)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetShrinkFactorsPerLevel([4, 2, 1] if min(fixed.GetSize()) >= 32 else [1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0] if min(fixed.GetSize()) >= 32 else [0])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2, minStep=1e-4, numberOfIterations=250,
    )
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetInitialTransform(transform, inPlace=True)
    method.Execute(fixed, moving)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moving", required=True)
    parser.add_argument("--fixed", required=True)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--dof", choices=(6, 12), type=int, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    fixed = sitk.ReadImage(args.fixed, sitk.sitkFloat32)
    moving = sitk.ReadImage(args.moving, sitk.sitkFloat32)
    rigid = sitk.Euler3DTransform(sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY,
    ))
    registration(fixed, moving, rigid)
    transform = rigid
    if args.dof == 12:
        transform = sitk.AffineTransform(rigid.GetMatrix(), rigid.GetTranslation(), rigid.GetCenter())
        registration(fixed, moving, transform)
    matrix = moving_to_fixed_ras(transform)
    if not np.isfinite(matrix).all() or np.linalg.det(matrix[:3, :3]) <= 0:
        raise ValueError("Registration returned an invalid moving-to-fixed affine.")
    np.savetxt(args.matrix, matrix, fmt="%.12g")
