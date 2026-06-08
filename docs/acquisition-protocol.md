# M-SWIR Acquisition Protocol

This protocol defines how future M-SWIR scenes should be collected so that the dataset supports low-visibility SWIR-to-RGB colorization rather than only image demonstration.

## Target Scene

The next acquisition round should focus on haze or low-visibility optical remote-sensing scenes. Priority scenes:

- road or traffic scenes with distant objects and asphalt surfaces
- urban building scenes with glass, concrete, window frames, and shadow boundaries
- industrial scenes with metal roofs, pipes, equipment shells, and regular geometric structures

The goal is to capture scenes where RGB contrast and color fidelity degrade under aerosols or fog while SWIR keeps useful structure and material response.

## Physical Variables to Record

Record the following fields for every scene in `data/processed/metadata/scene_conditions_template.csv`:

- location: longitude, latitude, altitude
- time: local acquisition time and timezone
- atmosphere: weather, visibility, relative humidity, temperature, aerosol or fog level
- illumination: direct sunlight, diffuse light, backlight, low light, shadow condition
- geometry: solar zenith/azimuth and sensor view zenith/azimuth when available
- sensor: exposure time, gain, lens, filter band, bit depth
- surface: dominant material, surface moisture, vegetation, water, asphalt, concrete, glass, metal
- registration: control-point count, checkpoint count, RMSE, maximum error

## Scene Selection Rationale

Scene selection should be driven by physical image formation:

- haze and fog reduce RGB contrast through atmospheric scattering and path radiance
- longer SWIR wavelengths are less sensitive to small-particle scattering than visible wavelengths under many low-visibility conditions
- water, vegetation, asphalt, concrete, glass, and metal show different reflectance or absorption behavior across SWIR bands
- paired RGB and multi-band SWIR images allow the benchmark to test whether multiple bands reduce the one-to-many uncertainty of SWIR-to-RGB color recovery

## Minimum Supplemental Round

For the next manuscript version, collect 2-4 supplemental scenes if the equipment schedule allows:

- one hazy road or traffic scene
- one hazy urban building scene
- optionally one hazy industrial scene
- optionally one matched clear-weather scene at a similar viewpoint

If matched clear/hazy pairs cannot be collected, the paper should describe the supplemental scenes as an initial degraded-condition extension rather than as a full weather-domain benchmark.

## Quality Control

Every accepted scene should pass:

- all five SWIR bands and the RGB image are present
- VIS/SWIR fields of view overlap after cropping
- registration checkpoint RMSE is recorded or explicitly marked as TODO
- no scene appears in more than one split
- raw image provenance and processing script version are recorded
