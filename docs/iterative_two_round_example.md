# Two rounds with four source positions per round

This example runs four source positions in each imaging round through the
existing two daisy-chained Hamilton MVP units. Round 1 uses **B01–B04** and round 2
uses **B05–B08**. Each source runs at **500 µL/min for 5 minutes**. Replace these
source assignments with the reagents in your protocol.

[Download the complete CSV](fluidics_two_rounds_four_sources.csv), or save the
following text as a `.csv` file. The `time` column is **minutes** and `pump` is
**µL/min**.

```csv
round,source,time,pump
1,B01,5,500
1,B02,5,500
1,B03,5,500
1,B04,5,500
1,SETUP,0,0
1,IMAGE,0,0
2,B05,5,500
2,B06,5,500
2,B07,5,500
2,B08,5,500
2,SETUP,0,0
2,IMAGE,0,0
```

## Run the example

1. Connect the reagent sources according to your configured B01–B08 routes.
   With the default mapping, B01–B07 are physical ports 2–8 on the first MVP;
   B08 uses port 1 of the second MVP through the first MVP's link port.
   Select the MVP port and disable valve simulation when using connected valves.
   Close ESI so the SDK can own the OB1 connection.
2. Confirm that the configured flow limit permits **500 µL/min**. This is
   **0.5 mL/min**, within the attached sensor's **5 mL/min** range. The configured
   pressure stop still applies: the default is 100 mbar, and the experiment stops
   if reaching the requested flow exceeds that threshold. Use limits qualified
   for your tubing and sample.
3. Open **Iterative Experiments**, load the CSV, and click **Run first fluidics
   round**. B01, B02, B03, and B04 each run for five minutes. The pump stops at
   the first `SETUP`, after the initial labeling steps.
4. Configure ROIs, channels, laser powers, exposure times, AO-grid if needed,
   the remaining standard imaging settings, and an MDA save path.
5. Click **Continue iterative experiment**. The first `IMAGE` acquires round 1.
   B05, B06, B07, and B08 then each run for five minutes, followed by the second
   `SETUP`.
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
time also includes valve movement, pressure settling, imaging, manual SETUP,
and any communication recovery. Successful recovery resumes the remaining step
time on the same valve; it does not compensate an uncertain delivered volume.

For configuration, source mapping, recovery, and cancellation details, see the
[iterative experiments guide](iterative_experiments.md).
