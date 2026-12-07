AUV YOLOv8n-seg model packages
==============================

This share folder contains model files and Jetson deployment instructions only.
The dataset is not included.

model_v1_original: original measurement runner.
model_v2_updated: recommended package with corrected mask mapping and perspective corner ordering.

For Jetson Nano deployment, extract the chosen folder and follow its jetson_deploy/README_JETSON.md.
The TensorRT engine must be built on the Jetson Nano.
