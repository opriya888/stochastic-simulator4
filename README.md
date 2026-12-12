# Stochastic Simulation Platform

Team: Oumsri Priya, Lauryn Henderson

A web tool for simulating chemical reaction models with the Gillespie algorithm. No programming needed.

## Run it

1. Install Python 3.9 or newer.
2. In this folder run:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Your browser opens the app. (To put it online, see **Deploy** below.)

## Use it

The app has two screens.

**Model & Simulate** is one page with three columns: controls, the model editor, and the plot.
1. Edit the model in the middle (an example is preloaded), or load a `.txt` file. Under the editor it says "Model OK" or shows an error with the line number.
2. On the left choose *Single run* or *Ensemble*, set end time, random seed, runs (N) and grid spacing (dt), then click **Run simulation**.
3. The plot appears on the right. Changing the **species** shown or the **individual runs** overlay updates it instantly without re-running.
4. Hover over the plot to read values, or **click a point** to list its time and value under the plot (shift-click for several). The camera icon at the top right of the plot saves it as a JPEG. Download the data as CSV under the plot. Under the editor, **Export** gives the model as Antimony text and as an SBML Level 3 file.
5. The same seed always gives the same result.

**Validation** runs tests V1 to V5. They use the model, seed, N, end time and dt from the first screen, and each result shows the settings it used. If you change a setting, the result is marked out of date until you run it again. **Run all tests** takes about a minute.

## Deploy (Streamlit Community Cloud)

1. Create a GitHub repository and upload the *contents* of this folder (so `app.py` is at the top level of the repo).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, pick the repository and branch, and set **Main file path** to `app.py`.
3. Click **Deploy**. Streamlit installs everything in `requirements.txt` automatically. Later pushes to GitHub redeploy the app.

Optional: add `tellurium` to `requirements.txt` to run V2 live on your own models. Without it V2 uses the saved results in `data/`.

## Model language

```
J1: A + B -> C; k1     # name optional; at most 2 reactant molecules
J3: 2 A -> D; k3
J4: -> A; k4           # synthesis
J5: D -> ; k5          # degradation
$X -> A; k6            # $ = boundary species (never changes)
A = 100                # initial counts (whole numbers)
k1 = 0.001             # rate constants

at time > 20: A = 0              # fixed-time event: at t = 20, set A to 0
at A > 150: k1 = 0, B = 5        # state event: the first time A exceeds 150
at time > 30: k1 = k2            # a value can be a number or another symbol
```
Rates are mass action. Every species and constant needs a value. Each event fires once. A state event fires when its condition goes from false to true, so it does not fire if it is already true at the start. Events can set species counts (whole numbers) or rate constants.

## Tests

```
pytest
python -m stochsim.validation      # prints V1-V5 results
```
- V1 steady-state spread (Poisson), V2 agreement with Tellurium, V3 seed test.
- V4 null event: a do-nothing event every 1.0 time units must not change the ensemble mean or SD.
- V5 event correctness: the mean after `at time > 20: A = 0` follows the ODE restarted from zero.

V2 uses Tellurium if installed (`pip install tellurium`). Without it, the example model is compared with the saved results in `data/tellurium_v2.json`. Tellurium's own Gillespie does not apply time-triggered events precisely, so V2 skips models with time events, and V4 and V5 check events against exact results instead.

## Layout

- `stochsim/parser.py` model language parser (including events)
- `stochsim/gillespie.py` direct method with events
- `stochsim/ensemble.py` time grid, mean, SD
- `stochsim/antimony.py` Antimony export
- `stochsim/sbml.py` SBML Level 3 export (libsbml)
- `stochsim/validation.py` V1-V5
- `app.py` Streamlit interface
- `tests/` pytest suite
