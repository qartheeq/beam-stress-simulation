# Tideway · Floating dock digital twin

A vessel lands off-centre on a floating maintenance dock. Can four ballast tanks level the deck without adding water?

[Download the standalone demo](https://github.com/qartheeq/beam-stress-simulation/raw/refs/heads/main/tideway/Tideway.html) and open the saved file in a browser. No installation or external scripts. The server edition adds WebSocket streaming and a read-only comparison with an external gauge.

![Tideway dashboard showing a 1,800 tonne vessel on an inclined dock](preview.png)

## Try it in a minute

1. Start with **Off-centre docking**. The vessel sits 6 m forward and 3 m to starboard. Read the four corner drafts. FP means forward port, FS forward starboard, AP aft port and AS aft starboard.
2. Press **Auto-level**. Over six seconds the simulator moves water toward the lighter side. Compare the initial heel of 2.65° with the final 0°. Total ballast stays at 1,200 t. Switch to **Plan view** to see how the load sits on the dock.
3. Choose **Ballast shortage**. Try again. The tanks run out of transferable water before the deck reaches level.
4. Select **Sensor drift** and watch the orange gauge diverge from the model. A warning appears above 10 cm of disagreement. **Export CSV** saves up to 30 seconds of the current run. Changing inputs starts a new run.

## Run the service

From the repository root, use Python 3.12 in a virtual environment.

```sh
python -m pip install -r tideway/requirements.txt
python -m uvicorn tideway.app:app --port 8000
```

Open [the dashboard](http://127.0.0.1:8000) or [API docs](http://127.0.0.1:8000/docs). An independent scenario runs for each WebSocket. Send one JSON case to /stream with mode demo, drift, balance or external. The server returns about eight frames per second. Reconnect to change settings.

```sh
curl http://127.0.0.1:8000/api/solve -H 'Content-Type: application/json' \
  -d '{"vessel_t":1800,"forward_m":6,"starboard_m":3,"tanks":[300,300,300,300]}'
```

### Optional draft gauge

Set TIDEWAY_TOKEN in the server environment before starting to enable authenticated input. From a trusted gauge adapter with the same secret, post a fresh reading at least once every five seconds. Select **External API** on the dashboard. The six-second transfer is disabled in external mode.

```sh
curl http://127.0.0.1:8000/api/readings -H "Authorization: Bearer $TIDEWAY_TOKEN" \
  -H 'Content-Type: application/json' -d '{"forward_port_m":2.95}'
```

External readings are shared with **all viewers**, timestamped at receipt and held in memory for a single process. Use only non-sensitive test data. Match the case inputs manually to the gauge setup. A stale reading becomes unavailable. Disagreement can indicate a modelling error as well as sensor bias. No commands leave the simulator.

## Model and boundaries

The fictional 72 × 28 × 6 m rectangular pontoon weighs 3,500 t with a centre of gravity 3 m above the keel. Vessel and ballast vertical centres are fixed at 9 m and 1.5 m. Tank centres are ±24 m longitudinally and ±10 m transversely. Positive offsets are forward and starboard. Draft is positive downward. Tanks are listed FP, FS, AP, AS. Mass is in metric tonnes and density in t/m³.

- Displaced volume V = mass / density. Mean draft T = V / (length × breadth).
- For each axis, metacentric height GM = T/2 + I/V − KG. KG is the mass-weighted vertical centre of gravity. The rectangular waterplane second moments are LB³/12 for heel and BL³/12 for trim.
- Each draft slope is the corresponding signed mass moment divided by total mass times GM. Add both linear contributions to T at each corner. Minimum freeboard is 6 m minus the largest corner draft.
- Auto-level targets zero first moments with constant total ballast. A diagonal tank adjustment preserves both moments. If the 0–600 t bounds prevent levelling, bisection finds the largest feasible fraction of the vessel moments that can be cancelled together. This is a feasible allocation, with no attempt to minimize pump energy. Linear interpolation illustrates a transfer without modelling pump rates.

**Educational only.** The entire vessel weight is assumed supported by the dock. Geometry is illustrative. A 2× visual tilt can be disabled. No waves, structural analysis, free-surface corrections, flooding, docking contact, pump dynamics or stability certification. Large angles, deck immersion or bottom emergence invalidate the approximation. The 5° and 10 cm flags are demo choices. Do not use for vessel operations.

Background reading: [US Naval Academy, Introduction to Naval Architecture, chapter 3](https://www.usna.edu/NAOE/_files/documents/Courses/EN400/02.03%20Chapter%203.pdf).

## Container and optional cloud deployment

```sh
docker build -t tideway ./tideway
docker run --rm -p 127.0.0.1:8000:8000 tideway
```

The optional [Azure Container Apps template](azure.bicep) uses an existing environment in the same resource group and a publicly pullable image you build. It exposes a public HTTPS demo with sensor ingestion disabled. It scales from zero to one replica. Review costs and the proposed changes first. No deployment runs on push.

```sh
az deployment group what-if --resource-group "$GROUP" --template-file tideway/azure.bicep \
  --parameters environmentName="$ENVIRONMENT" image="$IMAGE"
```

To deploy intentionally, replace what-if with create. For a private sensor deployment add viewer authentication, origin checks, TLS, rate limits and persistent shared telemetry storage before scaling out.

## Rebuild and test

Edit static/ and regenerate the standalone file. The Python server and offline JavaScript model are independently implemented and compared with seeded cases. Run from the repository root with Node 22.12+ or 24 and Python.

```sh
python tideway/build.py
python -m pip install httpx
python -m unittest tideway.test_tideway
node tideway/test_parity.mjs
```
