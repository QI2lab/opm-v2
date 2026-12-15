# Confocal projection

## Live and AO

1. Apply the system flat and run O2–O3 autofocus. Check standard **Projection**
   on a fluorescent target. Set **ImageGalvoRange** to 100 µm and exposure to 300 ms.
2. Select **OPM-live-mode → Confocal Projection**. In **OPM Settings**, keep
   **Top to bottom**, **ROI height 2148** and **ROI sweep 742.396 ms**.
   Start with a 1280-row slit and zero offset. Compare the central 868 rows
   to standard Projection. Keep the same ROI and sweep as you narrow the slit.
3. Try 128 rows, then 32. Change **Timing offset (rows)** to select one slab
   per frame. Positive values delay the projection. Large offsets can darken
   one edge of the field. Depth in micrometers requires an axial calibration.
4. For any sensorless AO schedule, choose **DAQ mode → confocal projection**,
   then **Copy Live settings to AO**. This copies the range and slit settings
   once. AO has independent controls, channel and power. Its results include
   the camera timing in the `confocal` attribute of `ao_results.zarr`.
   Saved images still use the chosen acquisition mode.

**Auto** for ROI height uses the smallest centered subarray with room for
the slit and offset. The row interval then changes with the height at a
fixed ROI sweep time. Live displays camera readbacks and AO displays planned
values. Live allows bottom-to-top readout for a direction check. It only
illuminates a band on this instrument. AO uses top-to-bottom readout.

## Timing

The DAQ runs its existing 10 kHz `projection` program. On the ORCA-Fusion BT,
progressive mode replaces global exposure with a positive programmable pulse
on **TIMING 2** (HamamatsuHam output `[1]`, wired to **Dev1/PFI0**). VSYNC
marks the start of first-row readout. Camera setup itself emits one pulse,
so the DAQ stays disarmed until that pulse has fallen. This wait occurs once
per configuration. Leaving the mode restores the original camera settings.

Let H be the ROI height, W the slit width, N the standard projection height
in rows and T the accepted line interval in µs. N is the scan distance divided
by sample pixel size, rounded down to a multiple of four on the Fusion BT.

| Quantity | Value |
| --- | --- |
| Requested line interval | 1000 × ROI sweep in ms / H |
| Row exposure in µs | W × T + 3.029411 |
| Pulse delay in µs | ((H − N − W) / 2 + offset) × T |
| Illuminated sweep in µs | N × T |

The camera quantizes these times. The DAQ uses the accepted pulse duration
rounded to its 0.1 ms sample interval. The supplied 100 µm setup gives
345.603 µs per row and a 299.983 ms pulse for a 300 ms projection.

## Bench check

With system flat, O3 autofocus at 47.09 µm and 405 nm at 10%, the 1280-row
image correlated 0.9952 with standard Projection. Two standard frames
correlated 0.9956. Both use all 1900 × 868 common pixels with no registration.
At 128 rows, offsets of −128, 0 and +128 produced different slabs at measured
delays of 154.830, 199.067 and 243.304 ms. At 32 rows, the AO snap and the
first streamed frame correlated 0.9916. These measurements are for one field.

See the [Fusion BT manual, section 11-2](https://www.hamamatsu.com/content/dam/hamamatsu-photonics/sites/static/sys/en/manual/C15440-20UP,-20UP01_IM_En.pdf).

## Published method and Dean Lab plugin comparison

The authors used LabVIEW for acquisition (see [Code availability](https://pmc.ncbi.nlm.nih.gov/articles/PMC10980818/)).
They [added the axial offset to a shared ramp](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-024-46693-y/MediaObjects/41467_2024_46693_MOESM1_ESM.pdf#page=16).
Their OPM used a scaling amplifier to drive the shear galvo from the
scan signal, including its offset
([Note 5 and Fig. 15](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-024-46693-y/MediaObjects/41467_2024_46693_MOESM1_ESM.pdf#page=24)).
Our closest reproduction is the two-galvo test below.

### Scan offset only

In a separate run, O3 autofocus from 45 µm selected 44.44 µm. We used the
system flat, 405 nm at 10%, a 100 µm scan and a 300 ms projection. The
[Dean Lab plugin](https://github.com/TheDeanLab/navigate-confocal-projection/blob/3e06509561cd53b3f9064cc020ef25df89052629/ConfocalProjectionPlugin/model/features/confocal_projection.py#L122-L190)
and [Navigate ramp generator](https://github.com/TheDeanLab/navigate/blob/ed5507900dee64df7c40431ef5ce06a2ebd0d9d2/src/navigate/model/waveforms.py#L140-L213)
generated the single-plane scan offline. We replayed it through our DAQ,
mapping `z` to the scan galvo and keeping shear and camera timing fixed.
This tests the waveform on our instrument. A full Navigate acquisition
could configure the [separate shear channel](https://github.com/TheDeanLab/navigate/blob/ed5507900dee64df7c40431ef5ce06a2ebd0d9d2/docs/source/05_reference/implementations/configurations/configuration_OPMv3.yaml#L209-L243)
differently.

At zero offset, all 3001 scan samples matched standard Projection exactly.
With a 1280-row slit the reference and camera-delay images correlated at
0.9956, the same as two standard frames. The table compares the reference
with camera delay at each offset using Pearson r over the same 1900 × 868
pixels without registration.

| Slit width | −128 rows | 0 rows | +128 rows |
| --- | ---: | ---: | ---: |
| 128 rows | 0.1479 | 0.9933 | 0.1881 |
| 32 rows | 0.0919 | 0.9863 | 0.1277 |

For +128 rows the plugin applied −0.638525 V to scan, while our method
delayed both ramps by 44.237 ms. Signs reversed for −128 rows. Undoing
the commanded 128-row translation in the reference images recovered the
centered slab (r = 0.9851–0.9919 over the middle 484 rows). The same
images correlated only 0.0068–0.2409 with the requested offset slabs.

### Coupled scan and shear offsets

With our calibration, shear voltage tracks scan voltage at a gain of
−0.00566 / 0.0433. We added +0.083465 V to shear alongside the scan
offset for +128 rows and reversed both signs for −128 rows. For a linear
ramp, delaying it by Δt changes its voltage by −slope × Δt wherever the
ramps overlap. TIMING 2 shifts both ramps together relative to the slit
([Figure 1f](https://www.nature.com/articles/s41467-024-46693-y#Fig1)).
Our camera triggers the DAQ. The paper triggers the camera during the ramp.

Across all four offset tests, the two-galvo and delay images correlated
at 0.9582–0.9944 over the middle 484 rows. Using every row whose entire
exposure fell inside both programmed light gates gave 0.9602–0.9947
(611 rows for the 128-row slit and 707 for the 32-row slit). Different scan endpoints
and light gates reduced agreement over all 868 rows to 0.7078–0.8843.
This one-field comparison does not calibrate absolute slab depth.
