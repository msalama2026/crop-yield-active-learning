# Data Acquisition & Manifest Format

This reference repository does **not** redistribute satellite imagery, meteorological reanalysis files, or ground-truth agricultural records.

## 1. External Public Data Sources
- **Sentinel-2 Multispectral Imagery (9 bands: RGB, RE1, RE2, RE3, NIR, SWIR1, SWIR2):**  
  Download from the Copernicus Data Space Ecosystem: https://dataspace.copernicus.eu/
- **ERA5-Land Meteorological Reanalysis (surface temperature, precipitation flux, solar radiation, VPD):**  
  Download from the Copernicus Climate Data Store (CDS): https://cds.climate.copernicus.eu/
- **Ground-Truth Crop Yield & Water Stress Labels:**  
  Supply district-level crop yield records and in-situ soil moisture / water stress labels mapped to your matched Sentinel-2 tiles and ERA5-Land time windows.

## 2. Expected `data/manifest.csv` Format
Save each preprocessed sample as NumPy arrays (`.npy`) and index them in `data/manifest.csv`:

| Column | Type | Description |
| :--- | :--- | :--- |
| `sentinel2_path` | string | Path to `.npy` array of shape `(9, H, W)` (`float32`) |
| `era5_path` | string | Path to `.npy` array of shape `(T, 4)` or `(T, 4, H_c, W_c)` (`float32`) |
| `yield_target` | float | Ground-truth crop yield target (continuous) |
| `stress_label` | int | Class index: `0` Low, `1` Moderate, `2` Severe, `3` Extreme Drought |
| `split` | string | One of `train`, `val`, or `test` |
