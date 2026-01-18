## Car Plate Detection Pipeline

<p>In this project a pipline is created which reads images from a repositiry and detects plates if exist in images. maybe one or more plates exist in an image. Then characters from each plate will be predicted and prediction will be save in json and text format in a directory.</p>

In this pipeline we have 2 models:

1) <code>plate_detector.pt</code> for detecting the plate in images.
2) <code>best.pt</code> for predicting the plate text.


Besides we have <code>real_data.yaml</code>. This is for defining the numbers and alphabets that will be predict via model.

Some other directories:

    .IMG_DIR = This directory is for images for prediction.
    .VIS_OUT = This directory is for implementing the predicted chars on the plates in images.
    .LAB_OUT = This directory is for predicted plate labels.
    .TXT_OUT = This directory is for predicted plate text.
    .JSON_OUT = This directory is for predicted plate json.