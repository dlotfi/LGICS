"""Symmetric CLAY similarity using centered text tangent spaces."""

from dataclasses import dataclass

import numpy as np


RANK = 50
MIN_NORM = 1e-12


@dataclass(frozen=True)
class Subspace:
    text_mean: np.ndarray
    basis: np.ndarray
    singular_values: np.ndarray
    numerical_rank: int
    reflectors: np.ndarray


def normalize(vectors, name):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > MIN_NORM)):
        raise ValueError(f"{name} has a nonfinite or degenerate norm")
    return vectors / norms


def log_map(center, vectors, object_keys=None):
    dots = np.clip(vectors @ center, -1.0, 1.0)
    tangents = vectors - (vectors @ center)[:, None] * center
    lengths = np.linalg.norm(tangents, axis=1)
    antipodes = np.flatnonzero((lengths <= MIN_NORM) & (dots < 0))
    if antipodes.size:
        affected = antipodes.tolist() if object_keys is None else [object_keys[i] for i in antipodes]
        raise ValueError(f"Spherical log is undefined at antipodes {affected}")
    angles = np.arctan2(lengths, dots)
    factors = np.divide(angles, lengths, out=np.ones_like(angles), where=lengths > MIN_NORM)
    return tangents * factors[:, None]


def householder_alignment(visual_mean, text_mean):
    midpoint = visual_mean + text_mean
    if np.linalg.norm(midpoint) <= MIN_NORM:
        midpoint = np.eye(len(visual_mean))[np.argmin(np.abs(visual_mean))]
        midpoint -= (midpoint @ visual_mean) * visual_mean
    midpoint = normalize(midpoint, "Householder midpoint")
    reflectors = np.stack((visual_mean - midpoint, midpoint - text_mean))
    lengths = np.linalg.norm(reflectors, axis=1, keepdims=True)
    return np.divide(reflectors, lengths, out=np.zeros_like(reflectors), where=lengths > MIN_NORM)


def rotate(vectors, reflectors):
    for reflector in reflectors:
        vectors = vectors - 2 * np.expand_dims(vectors @ reflector, -1) * reflector
    return vectors


def build_subspace(text_features, gallery_mean):
    text_mean = normalize(text_features.mean(axis=0), "Text mean")
    tangents = log_map(text_mean, text_features)
    centered = tangents - tangents.mean(axis=0)
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    cutoff = singular_values[0] * max(centered.shape) * np.finfo(centered.dtype).eps
    numerical_rank = int(np.count_nonzero(singular_values > cutoff))
    if numerical_rank == 0:
        raise ValueError("Text subspace has numerical rank zero")
    return Subspace(text_mean, right_vectors[:min(RANK, numerical_rank)].T,
                    singular_values, numerical_rank, householder_alignment(gallery_mean, text_mean))


def project(vectors, subspace, condition, object_keys):
    try:
        tangents = log_map(subspace.text_mean, rotate(vectors, subspace.reflectors), object_keys)
    except ValueError as error:
        raise ValueError(f"{condition} projection failed: {error}") from error
    coordinates = tangents @ subspace.basis
    norms = np.linalg.norm(coordinates, axis=1)
    invalid = np.flatnonzero(~np.isfinite(norms) | (norms <= MIN_NORM))
    if invalid.size:
        raise ValueError(f"{condition} projection failed for objects {[object_keys[i] for i in invalid]}")
    return coordinates / norms[:, None]


def validate_subspace(subspace, text_features, gallery_mean, sample):
    mean, basis = subspace.text_mean, subspace.basis
    dim = len(gallery_mean)
    npt = np.testing
    assert basis.shape == (dim, min(RANK, subspace.numerical_rank))
    assert subspace.reflectors.shape == (2, dim)
    npt.assert_allclose(np.linalg.norm(text_features, axis=1), 1, atol=1e-10, rtol=0)
    npt.assert_allclose(mean, normalize(text_features.mean(axis=0), "Text mean"), atol=1e-10, rtol=0)
    npt.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-10, rtol=0)
    projector = basis @ basis.T
    npt.assert_allclose(projector, projector.T, atol=1e-10, rtol=0)
    npt.assert_allclose(projector @ projector, projector, atol=1e-10, rtol=0)
    rotation_rows = rotate(np.eye(dim), subspace.reflectors)
    npt.assert_allclose(rotation_rows @ rotation_rows.T, np.eye(dim), atol=1e-10, rtol=0)
    npt.assert_allclose(rotate(gallery_mean, subspace.reflectors), mean, atol=1e-10, rtol=0)
    npt.assert_allclose(log_map(mean, text_features) @ mean, 0, atol=1e-10, rtol=0)
    tangents = log_map(mean, rotate(sample, subspace.reflectors))
    npt.assert_allclose(tangents @ mean, 0, atol=1e-10, rtol=0)
    reduced = normalize(tangents @ basis, "Reduced sample")
    full = normalize(tangents @ projector, "Full projected sample")
    npt.assert_allclose(reduced @ reduced.T, full @ full.T, atol=1e-10, rtol=0)
