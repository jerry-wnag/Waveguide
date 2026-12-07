# Support plugins

`WaveguideHD` accepts a `SupportOracle`, spatial index factory, and channel merger. The engine organizes intersections, directional tracking, and local dimension certificates. An oracle supplies the evidence rules for observations. Use `portable=True` to run the same plugin path in 3D and higher dimensions.

| Callback | Inputs | Result |
|---|---|---|
| `seed_mask(index)` | The observed points and their neighborhoods | One Boolean per input row |
| `advance(request)` | A batch of step origins, candidates, valid masks, costs, and local pitch | `Capture` with a survival decision, anchor index, updated center, and support count per batch row |
| `supports(query, evidence, epsilon)` | Query points, nearby observation points, and a distance tolerance | One Boolean per query |

Start with `RobustDistanceOracle` and override a single decision. The example narrows the tolerance for the chord queries. [Runnable example](../examples/03_custom_oracle_plugin.py)

```python
from waveguide import RobustDistanceOracle, WaveguideHD

class TightChordOracle(RobustDistanceOracle):
    def supports(self, query, evidence, epsilon):
        return super().supports(query, evidence, 0.90 * epsilon)

model = WaveguideHD(portable=True, support=TightChordOracle())
result = model.fit(points)
```

For geometric support, estimate admissibility using the nearby observations in `evidence`. For a density filter, set the foreground decision in `seed_mask` and use the same density convention in step and chord queries. For scanner occlusion, supply visibility information from the acquisition geometry and include it in `supports`. The protocol returns a support decision per query. Applications with an unknown visibility state can retain that state separately when interpreting a failed query.

The standard `Neighborhood` index implements the `SpatialIndex` protocol. Its backends are `tree` for the SciPy KD tree, `block` for exact block distances, and `balltree`. Pass `index_factory=lambda x: Neighborhood(x, backend="block")` for exact paired replay. The native 3D volume merger uses a separate AABB broad phase.

`PrincipalAngleMerger` implements the default portable channel and assignment behavior. `WaveguideV1(soft_shell=True)` exposes the native soft-shell ablation for ownership checks. The frozen benchmark uses the default hard assignment policy.

[Oracle protocol](../waveguide/support_oracle.py) · [Spatial index](../waveguide/spatial_index.py) · [Channel interfaces](../waveguide/channel_merger.py)
