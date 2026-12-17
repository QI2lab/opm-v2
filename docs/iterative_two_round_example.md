# Two rounds with four source positions per round

This example runs four named sources per imaging round through two
daisy-chained Hamilton MVP valves. Each source runs at **500 µL/min for
5 minutes**. Adjust the source order, flow, and duration for your protocol.

[Download the complete CSV](fluidics_two_rounds_four_sources.csv), or save the
following text as a `.csv` file. The `time` column is **minutes** and `pump` is
**µL/min**.

```csv
round,source,time,pump
1,ab1,5,500
1,adpt1,5,500
1,iri1,5,500
1,dnase,5,500
1,SETUP,0,0
1,IMAGE,0,0
2,ab2,5,500
2,adpt2,5,500
2,iri2,5,500
2,pbs,5,500
2,SETUP,0,0
2,IMAGE,0,0
```

## Run the example

1. Connect the reagents using the
   [valve port table](iterative_experiments.md#source-names-and-valve-ports).
   For physical valves, confirm **COM8** and disable valve simulation.
   Close ESI and use **Connect pump** in **Fluidics Controller** if needed.
2. Confirm that the configured flow limit permits **500 µL/min**. This is
   **0.5 mL/min**, within the attached sensor's **5 mL/min** range. OPM pauses
   flow for 10 seconds at `Fluidics.elveflow.pressure_limit_mbar`
   in `opm_config.json`. Use a limit qualified for your tubing and sample.
3. Open **Iterative Experiments**, load the CSV, and click **Run first fluidics
   round**. `ab1`, `adpt1`, `iri1`, and `dnase` each run for five minutes.
   The pump stops at the first `SETUP`.
4. Configure ROIs, channels, laser powers, exposure times, AO-grid if needed,
   the remaining standard imaging settings, and an MDA save path.
5. Click **Continue iterative experiment**. The first `IMAGE` acquires round 1.
   `ab2`, `adpt2`, `iri2`, and `pbs` then run for five minutes each.
   The pump stops at the second `SETUP`.
6. Review the newly labeled sample. Existing ROI geometry is retained, so you
   can adjust laser powers and exposure times. Click **Continue iterative
   experiment** again to acquire round 2.

The pump disables feedback and returns pressure to zero before every valve
change, during `SETUP`, and during `IMAGE`. Each `IMAGE` uses the current imaging
plan, including its AO policy, and saves a separate dataset under the experiment
folder: `round_0001/<chosen filename>` and `round_0002/<chosen filename>`.

If no adjustment is needed before round 2 imaging, omit `2,SETUP,0,0`; the first
Continue then runs both image rounds and their intervening fluidics automatically.

## Duration and nominal reagent volume

| Scope | Flow time | Nominal volume |
| --- | --- | --- |
| Each source step | 5 minutes | 2.5 mL |
| Each round: four sources | 20 minutes | 10 mL |
| Both rounds: eight source steps | 40 minutes | 20 mL |

Volumes are calculated from the requested flow and duration. Total experiment
time also includes valve movement and settling, imaging, manual SETUP,
and any communication recovery. Successful recovery resumes the remaining step
time on the same valve; it does not compensate an uncertain delivered volume.

For configuration, source mapping, recovery, and cancellation details, see the
[iterative experiments guide](iterative_experiments.md).
