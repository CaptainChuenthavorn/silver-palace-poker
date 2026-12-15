Store clean, tightly cropped reference images here for template matching:

- `ranks/`: one grayscale or color image per rank, named `2.png` through `10.png`, `J.png`, `Q.png`, `K.png`, and `A.png`.
- `suits/`: reserved for future custom-symbol shape templates; suit recognition currently reads the tiny colored suit pip.
- `face_colors/`: reserved for future calibrated face-art templates.

The current recognizer reads the tiny colored suit pip independently of face artwork. The project-specific suit-to-face-color mapping is Rose to Dark Red, Snowflake to Dark Blue, Moon to Yellow, and Feather to Green. Face color is assigned only to face ranks (J, Q, K, A).

Add labeled rank examples from a capture with `python tools/bootstrap_reference_templates.py <capture.png> --ranks A,A,J,8,6,6,5,2`. Rank labels are comma-separated in left-to-right order. New captures are appended as alternate templates for each rank, so multiple image scales and card appearances are supported. Ranks without any labeled examples correctly remain `UNKNOWN`.