"""Distance references. center = the label Z (3D box centre). near = the nearest point of the 3D box (collision distance)."""
import numpy as np


def z_nearest(Z, dim_l, dim_w, ry):
    """Nearest corner of the 3D box along the camera axis (KITTI: Z forward, ry = yaw around the vertical axis).
    A box corner sits at Z - sin(ry)*(+-l/2) + cos(ry)*(+-w/2); the smallest of the four is Z - (l/2*|sin ry| + w/2*|cos ry|).
    Vectorised over numpy arrays / pandas columns."""
    Z, l, w, ry = (np.asarray(x, float) for x in (Z, dim_l, dim_w, ry))
    return Z - (l / 2 * np.abs(np.sin(ry)) + w / 2 * np.abs(np.cos(ry)))
