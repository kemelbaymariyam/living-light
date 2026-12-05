# Window and chapel-painting scripts (copies)

These scripts made the stained-glass window and the chapel's SDXL paintings for this branch. They are copies from our main project repository (`infiniteworld`) and run there: they import its SDXL sampler modules (`campus_grand_zoom`, `grand_zoom_cn`, `campus_panorama_cn`), which are not part of this repository.

- `kaist_glass.py`
  - `gen-text`: the window from text, SDXL base only, with the ControlNet scale at 0.
  - `own-guide`: Canny edges of the generated window.
  - `hires`: the ×2/×4 detail passes, with the team ControlNet on those edges.
  - `texture`: the chapel paintings.
  - The `guide`/`gen` commands are the earlier photo-guided version and are not used for this result.
- `kaist_light_asset.py --lead paint --crop ...`: turns the ×4 painting into the Living Light glass asset (`outputs/v2/glass/church_s3/`).

The exact commands are in `README_KAIST.md`, section "Reproduce".
