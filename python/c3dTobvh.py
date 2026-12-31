## This is code for converting from c3d file to bvh file.

import sys
import os
import numpy as np
import math
import c3d
import copy

def load_c3d(c3d_path):
    with open(c3d_path, 'rb') as handle:
        reader = c3d.Reader(handle)
        # Preserve the previous millimetre default when POINT:UNITS is absent.
        param = reader.get('POINT:UNITS')
        units = param.string_value.strip().lower() if param is not None else 'mm'
        metres_per_unit = {'mm': 0.001, 'cm': 0.01, 'm': 1.0}
        if units not in metres_per_unit:
            raise ValueError(f'Unsupported C3D POINT:UNITS {units!r} in {c3d_path}')
        scale = metres_per_unit[units]
        labels = reader.point_labels
        total_points = []
        for i, points, analog in reader.read_frames():
            ps = []
            for point in points:
                p = np.zeros(3)

                p[0] = scale * point[1]
                p[1] = scale * point[2]
                p[2] = scale * point[0]
                
                ps.append(p)

            total_points.append(copy.deepcopy(ps))
        print(labels)
        print('Succesfully loaded c3d file')
        return labels, total_points, int(reader.header.frame_rate)






