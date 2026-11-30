"""Deterministic synthetic surface and photographic view with known correspondences."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from .placement import CONTACT_NAMES, PHOTO_SIZE, Contact, Placement


FIELD_WIDTH = 104.0
FIELD_HEIGHT = FIELD_WIDTH * PHOTO_SIZE[1] / PHOTO_SIZE[0]
PITCH_MM = 10
ROWS = COLUMNS = 4


def to_photo(x, y):
    width, height = PHOTO_SIZE
    return (
        (x + FIELD_WIDTH / 2) * width / FIELD_WIDTH - 0.5,
        (FIELD_HEIGHT / 2 - y) * height / FIELD_HEIGHT - 0.5,
    )


def from_photo(u, v):
    width, height = PHOTO_SIZE
    return (
        (u + 0.5) * FIELD_WIDTH / width - FIELD_WIDTH / 2,
        FIELD_HEIGHT / 2 - (v + 0.5) * FIELD_HEIGHT / height,
    )


def surface_height(x, y):
    radius = (x / 53) ** 2 + (y / 39) ** 2
    folds = (
        1.65 * np.cos(.22 * x + .82 * np.sin(y / 9) + .055 * y)
        + 1.1 * np.sin(.29 * y + .89 * np.cos(x / 14) - .058 * x)
        + .65 * np.cos(.36 * x + .41 * y)
    )
    return 17 - 9.5 * radius + folds * (1 - .48 * np.minimum(radius, 1))


def make_placement():
    angle = np.deg2rad(12)
    contacts = []
    for index, name in enumerate(CONTACT_NAMES):
        column = index % COLUMNS - (COLUMNS - 1) / 2
        row = (ROWS - 1) / 2 - index // COLUMNS
        x = float(PITCH_MM * (column * np.cos(angle) - row * np.sin(angle)) - 1)
        y = float(PITCH_MM * (column * np.sin(angle) + row * np.cos(angle)) + 1)
        contacts.append(Contact(name, to_photo(x, y), (x, y, float(surface_height(x, y)))))
    return Placement(tuple(contacts))


def make_surface():
    # Concentric elliptical rings keep the triangulation boundary smooth.
    angles = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    radii = np.linspace(1 / 48, 1, 48)[:, None]
    x = (51 * radii * np.cos(angles)).ravel()
    y = (37.5 * radii * np.sin(angles)).ravel()
    points = np.column_stack((np.r_[0, x], np.r_[0, y], surface_height(np.r_[0, x], np.r_[0, y])))
    ring_indices = np.arange(1, len(angles) + 1)
    next_indices = np.roll(ring_indices, -1)
    faces = [np.column_stack((np.zeros(len(angles), dtype=int), ring_indices, next_indices))]
    for offset in range(0, x.size - len(angles), len(angles)):
        inner, next_inner = ring_indices + offset, next_indices + offset
        outer, next_outer = inner + len(angles), next_inner + len(angles)
        faces.extend((
            np.column_stack((inner, outer, next_outer)),
            np.column_stack((inner, next_outer, next_inner)),
        ))
    triangles = np.vstack(faces)
    return pv.PolyData(points, np.column_stack((np.full(len(triangles), 3), triangles)).ravel())


# The same curves are drawn on both views so they can be used as visual landmarks.
VESSELS = (
    (5, ((-43, -19), (-34, -13), (-24, -13), (-12, -5), (-6, 4), (3, 8), (13, 11), (24, 15), (38, 20))),
    (3.5, ((-12, -5), (-17, 3), (-19, 12), (-18, 21), (-22, 30))),
    (3.3, ((3, 8), (3, 16), (0, 22), (6, 31), (11, 35))),
    (3.4, ((24, 15), (26, 7), (20, -2), (23, -10), (31, -17), (35, -24))),
    (3, ((-24, -13), (-21, -19), (-12, -25), (-2, -29), (5, -33))),
    (2.5, ((20, -2), (13, -3), (7, -9), (4, -15), (6, -22))),
    (2.4, ((-19, 12), (-28, 12), (-35, 17), (-42, 19))),
    (2, ((-6, 4), (-8, 10), (-7, 16), (-7, 24))),
    (2, ((-2, -29), (6, -27), (12, -25), (16, -19))),
    (2.8, ((37, -5), (41, 0), (40, 7), (45, 14))),
)


def vessel_curves():
    for width, coordinates in VESSELS:
        controls = np.array(coordinates)
        step = np.linspace(0, len(controls) - 1, 8 * len(controls))
        indices = np.minimum(step.astype(int), len(controls) - 2)
        t = (step - indices)[:, None]
        p0 = controls[np.maximum(indices - 1, 0)]
        p1 = controls[indices]
        p2 = controls[indices + 1]
        p3 = controls[np.minimum(indices + 2, len(controls) - 1)]
        curve = .5 * (
            2 * p1 + (-p0 + p2) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
            + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
        )
        x, y = curve.T
        yield width, x, y


def make_photo(placement):
    width, height = PHOTO_SIZE
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    x, y = from_photo(u, v)
    z = surface_height(x, y)
    dy, dx = np.gradient(z)
    rng = np.random.default_rng(804)
    grains = rng.normal(0, 1.8, z.shape)
    for size, amplitude in ((14, 12), (32, 8), (110, 5)):
        noise = rng.uniform(0, 255, size=(size, size)).astype(np.uint8)
        grains += (np.asarray(Image.fromarray(noise).resize(PHOTO_SIZE, Image.Resampling.BICUBIC)) / 255 - .5) * amplitude
    radius = (x / 51) ** 2 + (y / 37.5) ** 2
    light = (dx * 1.25 + dy * .86) * 330 + 12 * np.cos(x / 16 - y / 30) - 31 * radius + grains
    sulci = 20 * np.maximum(0, -np.cos(.226 * x + .82 * np.sin(y / 9) + .055 * y)) ** 7
    tissue = np.stack((175 + light - sulci, 110 + light - sulci, 91 + light - sulci), axis=-1)
    outer = np.stack((37 + grains, 34 + grains, 33 + grains), axis=-1)
    rim = np.clip((1 - radius) * 23, 0, 1)[..., None]
    image = Image.fromarray(np.clip(tissue * rim + outer * (1 - rim), 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image, "RGBA")
    for line_width, x, y in vessel_curves():
        pixels = list(zip(*to_photo(x, y)))
        draw.line(pixels, fill=(72, 26, 36, 150), width=round(line_width * 2.6), joint="curve")
        draw.line(pixels, fill=(156, 59, 59, 155), width=round(line_width * 1.45), joint="curve")
    corners = [placement.contact(name).photo_uv for name in ("G01", "G04", "G16", "G13")]
    centre = np.mean(corners, axis=0)
    frame = [tuple(centre + 1.2 * (point - centre)) for point in np.array(corners)]
    draw.line((frame[0], (frame[0][0] - 33, 0)), fill=(190, 184, 157, 170), width=25)
    draw.polygon(frame, fill=(232, 220, 180, 58), outline=(242, 229, 187, 150), width=2)
    for contact in placement.contacts:
        u, v = contact.photo_uv
        draw.ellipse((u - 11, v - 11, u + 11, v + 11), fill=(57, 45, 40, 178))
        draw.ellipse((u - 7, v - 7, u + 7, v + 7), fill=(237, 199, 114, 230))
    with BytesIO() as output:
        image.save(output, format="PNG")
        return output.getvalue()
