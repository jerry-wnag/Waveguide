"""Trial arbitration of 3D candidates with independently measured chords."""
import numpy as np

from waveguide._engine.baseline.waveguide import Ray
from waveguide._engine.chords import ChordProbe, chord_decode
from waveguide._engine.frames import FullSurface
from waveguide._engine.solid import SphericalHash
from waveguide._engine.waveguide_v02 import directions, unit


def surface_channels(model,seed,bank,normals):
    """Translate measured plane branches into overlapping spatial channel records."""
    p=model.points[seed]
    pitch=model.spacing[seed]
    runs=[i for i,count in enumerate(bank.count) if count>=2]
    output=[]
    for normal in normals:
        candidates=[]
        for i in runs:
            count=int(bank.count[i])
            anchors=bank.anchor[i,:count+1]
            deltas=model.points[anchors]-p
            span=np.linalg.norm(deltas,axis=1)
            far=span>=1.6*pitch
            residual=np.abs(deltas[far]@normal)
            if len(residual)<2 or np.quantile(residual,.9)>.65*pitch:
                continue
            samples=bank.support[i,:count]
            ray=Ray(bank.launch[i],anchors.tolist(),bank.center[i,:count+1].copy(),
                    [q[q>=0] for q in samples],float(bank.length[i]))
            candidates.append((span.max(),deltas[np.argmax(span)],ray))
        if len(candidates)<2:
            continue
        _,tangent,_=max(candidates,key=lambda row:row[0])
        axis=unit(tangent-(tangent@normal)*normal)
        rays=[ray for _,_,ray in candidates]
        width=model._width(rays,normal)
        output.append(model._surface(seed,np.array([axis,np.cross(normal,axis)]),
                                     rays,width,1.))
    return output


class ChordSurface(FullSurface):
    def __init__(self,points,*,test_inball=False,inball_min_ratio=1.18,**kwargs):
        super().__init__(points,**kwargs)
        if not np.isfinite(inball_min_ratio) or inball_min_ratio<=0:
            raise ValueError("inball_min_ratio must be finite and positive")
        self.test_inball=test_inball
        self.inball_min_ratio=float(inball_min_ratio)

    def fit(self,**kwargs):
        self.chord_checks=0
        self.chord_rejected=0
        self.chord_split_channels=0
        self.inball_diagnostics={"inball_candidate_count":0,"inball_eligible_count":0,
                                  "inball_candidates_tested":0,"inball_occupancy_passes":0,
                                  "inball_max_radius_ratio":0.,"graph_triangles":0}
        if self.n<3:
            return super().fit(**kwargs)
        self.chord_probe=ChordProbe.share_geometry(self)
        pitch=float(np.median(self.chord_probe.spacing))
        with SphericalHash(self.geo,self.points,pitch) as self.chord_grid:
            result=super().fit(**kwargs)
        result.stats.update(chord_checks=self.chord_checks,chord_rejected=self.chord_rejected,
                            chord_split_channels=self.chord_split_channels,
                            **self.inball_diagnostics,
                            inball_min_ratio=self.inball_min_ratio)
        return result

    def seed(self,point):
        self.local_buffers.chord_result=None
        channels,count=super().seed(point)
        checked=self.local_buffers.chord_result
        if checked is None:
            return channels,count
        bank,surfaces=checked
        return (surfaces or channels),count+len(bank.launch)

    def _is_volume(self,axes,halves,spans,sectors,seed,shoot):
        candidate=super()._is_volume(axes,halves,spans,sectors,seed,shoot)
        if candidate is None or not hasattr(self,"chord_grid"):
            return candidate
        bank=self.chord_probe.probe(seed,directions(64))
        diagnostics={}
        solid,planes,_=chord_decode(self.chord_probe,seed,readout=bank,grid=self.chord_grid,
                                    test_inball=self.test_inball,short_circuit=True,
                                    min_radius_ratio=self.inball_min_ratio,diagnostics=diagnostics)
        for key,value in diagnostics.items():
            if key=="inball_max_radius_ratio":
                self.inball_diagnostics[key]=max(self.inball_diagnostics.get(key,0.),value)
            else:
                self.inball_diagnostics[key]=self.inball_diagnostics.get(key,0)+value
        surfaces=surface_channels(self,seed,bank,planes) if len(planes)>=2 else []
        self.local_buffers.chord_result=(bank,surfaces)
        with self._volume_lock:
            self.chord_checks+=1
            self.chord_rejected+=int(not solid)
            self.chord_split_channels+=len(surfaces)
        return candidate if solid else None
