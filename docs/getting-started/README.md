# Run a statechart

From the repository root, use Go 1.24 or later to validate the
[traffic light](../../testdata/traffic_light.json) and send two timer events.

```sh
go run ./cmd/sc validate testdata/traffic_light.json
go run ./cmd/sc step -e TIMER -e TIMER testdata/traffic_light.json
```

Validation prints `VALID`. The light starts at `green`, moves to `yellow`
on the first event, and reaches `red` on the second. The step command
prints the active states, including the root.

```text
__root__
red
```

Add a third `-e TIMER` before the filename to return to `green`.

See the [Go examples](../../semantics/v1/examples) for hierarchical and
parallel charts and the [execution rules](../../FORMAL_SEMANTICS.md)
for how the machine selects transitions.
