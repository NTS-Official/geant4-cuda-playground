"""Shared geometry for native transport and the independent GATE reference."""
import numpy as np

CASES = ('water', 'layers', 'inserts', 'no-bone', 'slab')


def geometry(case):
    if case not in CASES:
        raise ValueError(f'Unknown phantom: {case}')
    boxes = []
    source = 'beam'
    if case in ('layers', 'slab'):
        boxes = [dict(material=1, low_cm=[0, 0, 5], high_cm=[20, 20, 11]),
                 dict(material=2, low_cm=[0, 0, 11], high_cm=[20, 20, 15])]
        if case == 'slab':
            source = 'broad'
    elif case in ('inserts', 'no-bone'):
        source = 'point'
        boxes = [dict(material=1, low_cm=[2, 3, 3], high_cm=[9, 17, 17])]
        if case == 'inserts':
            boxes.append(dict(material=2, low_cm=[12, 4, 4], high_cm=[14, 16, 16]))
    return dict(case=case, side_cm=20.0, cells=200, source=source, boxes=boxes)


def reference(scene, table):
    """Probability mass, including histories that leave before any collision."""
    if scene['source'] != 'beam':
        return None, None
    z, step = np.linspace(0, scene['side_cm'], scene['cells'], endpoint=False, retstep=True)
    material = np.zeros(len(z), dtype=int)
    for box in scene['boxes']:
        mid = z + step / 2
        material[(mid >= box['low_cm'][2]) & (mid < box['high_cm'][2])] = box['material']
    tau = np.cumsum(table[-1, material].sum(axis=1) * step)
    survival = np.exp(-tau)
    return float(survival[-1]), (-np.diff(survival, prepend=1.)).tolist()
